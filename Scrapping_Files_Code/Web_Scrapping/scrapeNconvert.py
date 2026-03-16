# Recommended filename: lok_sabha_ocr_to_md.py  (no special characters)

import json
import os
import sys
import argparse
import time
import re
from urllib.parse import urljoin
import gc
import traceback
import signal
from io import BytesIO
from datetime import datetime, date
from pathlib import Path
from collections import defaultdict

import requests
from bs4 import BeautifulSoup
import pdfplumber
from mistralai import Mistral
from dotenv import load_dotenv
from dateutil import parser as date_parser
import yaml
from pymongo import MongoClient
load_dotenv()  # Loads variables from .env file

class MistralOCRConverter:
    """Convert PDF bytes to JSON using Mistral OCR API"""
    
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv("MISTRAL_API_KEY")
        if not self.api_key:
            raise ValueError("MISTRAL_API_KEY not found in environment variables or .env file")
        self.client = Mistral(api_key=self.api_key)
    
    def convert_pdf_to_json(self, pdf_bytes, pdf_filename):
        print(f"\n{'='*60}")
        print("🔄 MISTRAL OCR - PDF to JSON Converter")
        print(f"{'='*60}")
        print(f"📄 Input:  {pdf_filename}")
        print(f"{'='*60}\n")
        
        try:
            pdf_bytes.seek(0)
            pdf_content = pdf_bytes.read()  # ← Convert BytesIO → plain bytes
            
            file_size_mb = len(pdf_content) / (1024 * 1024)
            print(f"   File size: {file_size_mb:.1f} MB")
            if file_size_mb > 20:
                print("   ⚠️ Warning: Large PDF – upload may be slow or fail")
            
            print("☁️  Uploading PDF file...")
            
            uploaded_file = None
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    uploaded_file = self.client.files.upload(
                        file={
                            "file_name": pdf_filename,
                            "content": pdf_content,
                        },
                        purpose="ocr"
                    )
                    break
                except Exception as e:
                    print(f"   ⚠️ Upload failed (Attempt {attempt+1}/{max_retries}): {e}")
                    if attempt < max_retries - 1:
                        wait = (attempt + 1) * 5
                        print(f"   ⏳ Retrying in {wait}s...")
                        time.sleep(wait)
                    else:
                        raise e
            
            file_id = uploaded_file.id
            print(f"   ✓ Uploaded with ID: {file_id}")
            
            print("\n🤖 Processing with Mistral OCR...")
            
            ocr_response = None
            for attempt in range(max_retries):
                try:
                    ocr_response = self.client.ocr.process(
                        model="mistral-ocr-latest",
                        document={
                            "type": "file",
                            "file_id": file_id
                        },
                        include_image_base64=False
                    )
                    break 
                except Exception as e:
                    print(f"   ⚠️ OCR Process failed (Attempt {attempt+1}/{max_retries}): {e}")
                    if attempt < max_retries - 1:
                         # Check for 500/503 explicitly if possible, or just retry all exceptions here safely
                         wait = (attempt + 1) * 10 
                         print(f"   ⏳ Retrying in {wait}s...")
                         time.sleep(wait)
                    else:
                        raise e
            
            result = {
                "model": ocr_response.model,
                "usage_info": {
                    "pages_processed": ocr_response.usage_info.pages_processed,
                    "doc_size_bytes": ocr_response.usage_info.doc_size_bytes 
                        if hasattr(ocr_response.usage_info, 'doc_size_bytes') 
                        else len(pdf_content)
                },
                "pages": [],
                "metadata": {
                    "source_filename": pdf_filename,
                    "conversion_timestamp": datetime.now().isoformat()
                }
            }
            
            for page in ocr_response.pages:
                page_data = {
                    "index": page.index,
                    "markdown": page.markdown,
                }
                if page.dimensions:
                    page_data["dimensions"] = {
                        "width": page.dimensions.width,
                        "height": page.dimensions.height,
                        "dpi": page.dimensions.dpi if hasattr(page.dimensions, 'dpi') else None
                    }
                result["pages"].append(page_data)
                
                if (page.index + 1) % 10 == 0:
                    print(f"   ⏳ Processed {page.index + 1} pages...")
            
            total_pages = len(result["pages"])
            print(f"   ✓ Processed {total_pages} pages")
            
            print(f"\n{'='*60}")
            print("✅ OCR CONVERSION COMPLETE!")
            print(f"{'='*60}\n")
            
            return result
        
        except Exception as e:
            print(f"❌ OCR / Upload failed: {str(e)}")
            if hasattr(e, 'response') and hasattr(e.response, 'text'):
                print("   Response details:", e.response.text[:500])
            raise
            
class MongoStorage:
    """Manages storage of Markdown and metadata in MongoDB"""
    def __init__(self, uri="mongodb://localhost:27017/", db_name="LokVani", collection_name="markdown_data"):
        try:
            self.client = MongoClient(uri, serverSelectionTimeoutMS=5000)
            self.db = self.client[db_name]
            self.collection = self.db[collection_name]
            # Verify connection
            self.client.server_info()
            print(f"✅ Connected to MongoDB: {uri} (DB: {db_name}, Collection: {collection_name})")
        except Exception as e:
            print(f"❌ MongoDB Connection failed: {e}")
            raise

    def clear_collection(self):
        try:
            self.collection.drop()
            print(f" 🗑️  Dropped collection: {self.collection.name}")
        except Exception as e:
            print(f" ❌ Failed to drop collection: {e}")

    def save_markdown(self, markdown_content, metadata):
        try:
            # Extract filename and date
            filename = metadata.get("pdf_filename") or metadata.get("Filename")
            
            # Extract date from filename (e.g., lsd_18_4_01-02-2025_eng_editorial.pdf -> 01-02-2025)
            date_val = "unknown"
            if filename:
                match = re.search(r'(\d{2}-\d{2}-\d{4})', filename)
                if match:
                    date_val = match.group(1)
            
            # Define document with custom _id, date field, and cleaned markdown
            document = {
                "markdown": markdown_content,
                "metadata": metadata,
                "pdf_url": metadata.get("pdf_url"),
                "date": date_val
            }
            
            if filename:
                document["_id"] = filename
                # Use replace_one with upsert=True to either insert or update based on filename _id
                result = self.collection.replace_one({"_id": filename}, document, upsert=True)
                if result.upserted_id:
                    return result.upserted_id
                else:
                    return "Updated Existing Record"
            else:
                # Fallback if no filename is found (unlikely but safe)
                result = self.collection.insert_one(document)
                return result.inserted_id
                 
        except Exception as e:
            print(f"❌ Failed to save to MongoDB: {e}")
            return None


class LokSabhaDebatesScraper:
    def __init__(self, base_url="https://eparlib.sansad.in"):
        self.base_url = base_url
        self.ocr_converter = MistralOCRConverter()
        
        self.md_dir = "scraped_data_md"
        self.failed_dir = "scraped_data_failed"
        self.error_log = "scraping_errors.log"
        
        os.makedirs(self.md_dir, exist_ok=True)
        os.makedirs(self.failed_dir, exist_ok=True)
        
        self.mongo_storage = None
        self.no_local_save = False
        
        self.graphrag_enabled = False
        self.graphrag_url = None
        self.existing_graphrag_files = set()
        
        self.ingestion_log_file = "ingestion_log.json"
        self.processed_log_file = "processed_files.txt"
        
        self.stats = {
            "success": 0,
            "failed": 0,
            "total_processed": 0,
            "tables_bordered": 0,
            "tables_text_alignment": 0
        }
        
        # Load expected record counts and initialize progress tracking
        self.expected_counts = self.load_expected_counts()
        self.year_progress = defaultdict(int)
        
        # Ensure processed log exists
        if not os.path.exists(self.processed_log_file):
            with open(self.processed_log_file, "w") as f:
                pass

        self.should_stop = False
        signal.signal(signal.SIGINT, self._signal_handler)
    
    def fetch_graphrag_existing(self):
        """Fetch existing files from GraphRAG to prevent duplicates"""
        if not self.graphrag_enabled or not self.graphrag_url:
            return
            
        print(f"\n{'='*80}")
        print("🔍 Fetching existing GraphRAG documents to prevent duplicates...")
        try:
            url = f"{self.graphrag_url.rstrip('/')}/api/v1/documents"
            headers = {
                "X-Tenant-ID": "default",
                "X-Workspace-ID": "default"
            }
            # Fetch a large page size to ensure we get all docs
            params = {"page": 1, "page_size": 10000}
            
            response = requests.get(url, headers=headers, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            documents = data.get("documents", [])
            
            # Use title (which represents our filename in our storage logic)
            self.existing_graphrag_files = {
                doc.get("title") for doc in documents if doc.get("title")
            }
            print(f" ✓ Found {len(self.existing_graphrag_files)} existing documents in GraphRAG.")
            print(f"{'='*80}\n")
        except Exception as e:
            print(f" ❌ Failed to fetch existing GraphRAG documents: {e}")
            print(f"{'='*80}\n")

    def upload_to_graphrag(self, md_content, filename):
        """Synchronously upload a single markdown file to GraphRAG"""
        if not self.graphrag_enabled or not self.graphrag_url:
            return False
            
        print(f" 🧠 Sending to GraphRAG (Synchronous)...")
        try:
            url = f"{self.graphrag_url.rstrip('/')}/api/v1/documents"
            headers = {
                "X-Tenant-ID": "default",
                "X-Workspace-ID": "default",
                "Content-Type": "application/json"
            }
            payload = {
                "content": md_content,
                "title": filename,
                "async_processing": False # MUST block and wait for GraphRAG
            }
            
            # Longer timeout since we're holding synchronous waiting for the processing pipeline
            response = requests.post(url, headers=headers, json=payload, timeout=300)
            response.raise_for_status()
            
            data = response.json()
            doc_id = data.get("document_id")
            
            print(f" ✓ GraphRAG Ingestion Complete! (Doc ID: {doc_id})")
            
            # Print extraction metadata if available
            if "entity_count" in data and "relationship_count" in data:
                print(f"    - Entities: {data.get('entity_count')}")
                print(f"    - Relationships: {data.get('relationship_count')}")
                
            return True
            
        except requests.exceptions.HTTPError as he:
            if he.response.status_code == 413:
                print(" ❌ Error: GraphRAG File Too Large (413 Payload Too Large)")
            else:
                print(f" ❌ Error: GraphRAG HTTP Error ({he.response.status_code}) -> {he.response.text[:200]}")
            return False
        except Exception as e:
            print(f" ❌ Error uploading to GraphRAG: {e}")
            return False

    def load_expected_counts(self):
        """Load expected record counts from records_per_year.txt."""
        expected = {}
        try:
            txt_path = os.path.join(os.path.dirname(__file__), "records_per_year.txt")
            if os.path.exists(txt_path):
                with open(txt_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("Year") and not line.startswith("-") and not line.startswith("TOTAL") and not line.startswith("="):
                            parts = line.split()
                            if len(parts) >= 2 and parts[0].isdigit():
                                year = int(parts[0])
                                count = int(parts[1])
                                expected[year] = count
                print(f"✓ Loaded expected counts for {len(expected)} years from records_per_year.txt")
            else:
                print("⚠️  records_per_year.txt not found - progress tracking unavailable")
        except Exception as e:
            print(f"⚠️  Failed to load records_per_year.txt: {e}")
        return expected
    
    def _signal_handler(self, signum, frame):
        print("\n\n⚠️ Interrupt signal received (Ctrl+C)")
        print("🛑 Stopping gracefully...")
        self.should_stop = True

    def load_ingestion_log(self):
        data = {}
        if os.path.exists(self.ingestion_log_file):
            try:
                with open(self.ingestion_log_file, "r") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"⚠️ Failed to load ingestion log: {e}")
        
        # Return simple data (processed_files will be handled by append logic)
        return data

    def save_ingestion_log(self, data):
        try:
            # Save state to JSON (overwrite)
            with open(self.ingestion_log_file, "w") as f:
                # We don't save the full file list here anymore
                clean_data = {k:v for k,v in data.items() if k != "processed_files"}
                json.dump(clean_data, f, indent=4)
            
            # Append files to TXT if present
            if "processed_files" in data and data["processed_files"]:
                 with open(self.processed_log_file, "a", encoding="utf-8") as f:
                     for item in data["processed_files"]:
                         f.write(f"{item}\n")
                         
        except Exception as e:
            print(f"⚠️ Failed to save log: {e}")

    def log_failure(self, url, error, index=None):
        try:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f"failed_{index if index else 'unknown'}_{ts}.json"
            path = Path(self.failed_dir) / fname
            
            failure_data = {
                "url": url,
                "error": str(error),
                "timestamp": datetime.now().isoformat(),
                "index": index
            }
            
            with open(path, "w", encoding="utf-8") as f:
                json.dump(failure_data, f, indent=4)
            print(f" ❌ Failure details saved to: {path}")
                
        except Exception as e:
            print(f"⚠️ Failed to log failure details: {e}")
    
    
    def _get_session(self):
        session = requests.Session()
        session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        })
        adapter = requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=1, max_retries=2)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session
    
    def log_error(self, message, context=None):
        try:
            with open(self.error_log, "a", encoding="utf-8") as f:
                f.write("\n" + "=" * 100 + "\n")
                f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ERROR\n")
                f.write(f"{'-' * 100}\n")
                f.write(f"Message: {message}\n")
                if context:
                    f.write("\nContext:\n")
                    for k, v in context.items():
                        if isinstance(v, str) and len(v) > 200:
                            v = v[:200] + "... (truncated)"
                        f.write(f" {k}: {v}\n")
                f.write("=" * 100 + "\n")
        except Exception as e:
            print(f"⚠️ Failed to write to error log: {e}")
    
    def extract_metadata(self, soup, url):
        metadata = {}
        try:
            for table in soup.find_all("table"):
                for row in table.find_all("tr"):
                    cells = row.find_all("td")
                    if len(cells) == 2:
                        k = cells[0].get_text(strip=True).replace(":", "").strip()
                        v = cells[1].get_text(strip=True)
                        if k and v:
                            metadata[k] = v
            
            pdf_link = soup.find("a", href=re.compile(r"\.pdf", re.I))
            if pdf_link:
                metadata["pdf_url"] = urljoin(self.base_url, pdf_link["href"])
                metadata["pdf_filename"] = pdf_link.get_text(strip=True) or "unnamed.pdf"
        except Exception as e:
            self.log_error("Metadata extraction failed", {"url": url, "error": str(e)})
        
        metadata["source_url"] = url
        metadata["scrape_timestamp"] = datetime.now().isoformat()
        return metadata
    
    def _parse_date(self, date_str):
        if not date_str:
            return None
        
        date_str = date_str.strip()
        print(f"  [DEBUG] Raw date string: '{date_str}'")
        
        try:
            dt = date_parser.parse(date_str, dayfirst=True)
            parsed = dt.date()
            print(f"  [DEBUG] Parsed successfully: {parsed}")
            return parsed
        except Exception as e:
            print(f"  [DEBUG] dateutil failed: {e}")
        
        formats = ["%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d.%m.%Y", "%d %b %Y", "%d %B %Y"]
        for fmt in formats:
            try:
                dt = datetime.strptime(date_str, fmt)
                print(f"  [DEBUG] Parsed with fallback '{fmt}': {dt.date()}")
                return dt.date()
            except ValueError:
                continue
        
        print("  [DEBUG] All formats failed → None")
        return None
    
    def _is_in_date_range(self, metadata, start_date, end_date):
        date_keys = ["Date", "Debate Date", "Date of Debate", "Sitting Date"]
        for key in date_keys:
            if key in metadata:
                parsed = self._parse_date(metadata[key])
                if parsed:
                    in_range = start_date <= parsed <= end_date
                    print(f"  [DEBUG] Date {parsed} in range? {in_range}")
                    return in_range
        print("  [DEBUG] No valid date found → skipping")
        return False
    
    def _is_likely_real_table(self, table_data):
        if not table_data or len(table_data) < 2:
            return False
        row_count = len(table_data)
        col_count = len(table_data[0]) if table_data[0] else 0
        if row_count <= 2 and col_count <= 3:
            return False
        if col_count <= 2 and row_count < 5:
            return False
        consistent_rows = sum(1 for row in table_data if len(row) == col_count)
        if consistent_rows / row_count < 0.7:
            return False
        non_empty_cells = sum(
            1 for row in table_data 
            for cell in row 
            if cell and str(cell).strip()
        )
        if non_empty_cells < row_count * col_count * 0.45:
            return False
        return True
    
    def detect_tables(self, pdf_bytes):
        pdf_bytes.seek(0)
        detection_stats = {'bordered': 0, 'text_alignment': 0}
        table_metadata = []
        try:
            with pdfplumber.open(pdf_bytes) as pdf:
                for i, page in enumerate(pdf.pages):
                    page_tables = []
                    
                    bordered_tables = page.extract_tables(table_settings={
                        "vertical_strategy": "lines",
                        "horizontal_strategy": "lines",
                        "snap_tolerance": 3,
                        "intersection_tolerance": 3
                    })
                    
                    for table_data in bordered_tables:
                        if self._is_likely_real_table(table_data):
                            page_tables.append({
                                "type": "bordered",
                                "confidence": "high",
                                "data": table_data
                            })
                            detection_stats['bordered'] += 1
                    
                    borderless_tables = page.extract_tables(table_settings={
                        "vertical_strategy": "text",
                        "horizontal_strategy": "lines_strict",
                        "min_words_vertical": 6,
                        "min_words_horizontal": 5,
                        "intersection_tolerance": 10,
                        "text_tolerance": 3,
                        "snap_tolerance": 4,
                    })
                    
                    processed_tables = set()
                    for table_data in bordered_tables + borderless_tables:
                        table_key = tuple(tuple(str(c) for c in row) for row in table_data)
                        if table_key in processed_tables:
                            continue
                        if self._is_likely_real_table(table_data):
                            page_tables.append({
                                "type": "text-aligned",
                                "confidence": "medium",
                                "data": table_data
                            })
                            detection_stats['text_alignment'] += 1
                            processed_tables.add(table_key)
                    
                    table_metadata.append(page_tables)
            
            return table_metadata, detection_stats, None
        except Exception as e:
            error_msg = str(e)
            print(f" ❌ Table detection failed: {error_msg[:60]}...")
            return None, None, error_msg
    
    def _clean_page_markdown(self, text):
        text = re.sub(r'^\d{2}\.\d{2}\.\d{4}\n\d+\n', '', text, flags=re.M)
        text = re.sub(r'\.\.\. \(Interruptions\)', '', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'!\[img-\d+\.jpeg\]\(img-\d+\.jpeg\)', '', text)
        return text.strip()
    
    def _tables_to_md(self, tables):
        if not tables:
            return ""
        md = ""
        seen = set()
        for table in tables:
            data = table.get("data", [])
            key = tuple(tuple(str(c) for c in row) for row in data)
            if key in seen:
                continue
            seen.add(key)
            
            if data:
                md += "| " + " | ".join(str(c) for c in data[0]) + " |\n"
                md += "| " + " | ".join(["---"] * len(data[0])) + " |\n"
                for row in data[1:]:
                    md += "| " + " | ".join(str(c) for c in row) + " |\n"
                md += "\n"
        return md
    
    def scrape_debate_page(self, url, index, start_date, end_date):
        print(f"\n{'='*80}")
        print(f"📄 [{index}] Processing Debate")
        print(f"{'='*80}")
        print(f" 🔗 URL: {url}")
        
        session = self._get_session()
        try:
            print(f" 🌐 Fetching page...")
            r = session.get(url, timeout=30)
            r.raise_for_status()
            soup = BeautifulSoup(r.content, "html.parser")
            print(f" ✓ Page loaded")
            
            metadata = self.extract_metadata(soup, url)
            metadata["scrape_index"] = index
            
            if not self._is_in_date_range(metadata, start_date, end_date):
                print(f" ⚠️ Date out of range - Skipping")
                return None, None
            
            if "pdf_url" not in metadata:
                print(f" ℹ️  No PDF link found - Treating as Category/Collection")
                
                # Generate simple markdown for collection
                frontmatter_data = {
                    "type": "collection",
                    "url": url,
                    "title": soup.title.string.strip() if soup.title else "Unknown Collection",
                    "scrape_timestamp": datetime.now().isoformat()
                }
                
                # Add extracted table metadata
                frontmatter_data.update(metadata)
                
                # Create minimalist Markdown
                yaml_frontmatter = yaml.dump(frontmatter_data, sort_keys=True, allow_unicode=True)
                md_content = f"---\n{yaml_frontmatter.strip()}\n---\n\n# {frontmatter_data['title']}\n\n[Original Link]({url})\n\n**Category/Collection Page** (No PDF content)."
                
                # Save locally (if enabled)
                # Use a specific filename prefix for collections
                sanitized_title = re.sub(r'[^\w\-_]', '_', frontmatter_data['title'])[:50]
                fname = f"collection_{index:04d}_{sanitized_title}.md"
                path = Path(self.md_dir) / fname
                
                if not self.no_local_save:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(md_content)
                    print(f" 💾 Saved Collection MD: {path}")
                else:
                    print(f" ⏭️  Skipping local save (--no_local)")

                if self.mongo_storage:
                    mongo_id = self.mongo_storage.save_markdown(md_content, frontmatter_data)
                    if mongo_id:
                        print(f" 🗳️  Stored Collection in MongoDB with ID: {mongo_id}")
                
                self.stats["success"] += 1
                self.stats["total_processed"] += 1
                return path, True

            # Standard PDF Processing
            
            print(f" 📎 PDF: {metadata.get('pdf_filename', 'N/A')}")
            
            print(f" 📥 Downloading PDF...")
            r = session.get(metadata["pdf_url"], stream=True, timeout=60)
            r.raise_for_status()
            pdf_bytes = BytesIO()
            size = 0
            for chunk in r.iter_content(8192):
                pdf_bytes.write(chunk)
                size += len(chunk)
            print(f" ✓ Downloaded {size / (1024*1024):.1f} MB")
            
            pdf_bytes.seek(0)
            tables_meta, detection_stats, table_error = self.detect_tables(pdf_bytes)
            if table_error:
                print(f" ❌ Table detection failed: {table_error[:60]}...")
                return None, None
            
            pdf_bytes.seek(0)
            ocr_result = self.ocr_converter.convert_pdf_to_json(pdf_bytes, metadata["pdf_filename"])
            
            # Add tables to OCR pages
            for i, page in enumerate(ocr_result["pages"]):
                if i < len(tables_meta):
                    page["tables"] = tables_meta[i]
            
            # Build clean Markdown with minimal YAML frontmatter for RAG
            frontmatter_data = {
                "pdf_url": metadata.get("pdf_url"),
                "pdf_filename": metadata.get("pdf_filename")
            }
            
            yaml_frontmatter = yaml.dump(frontmatter_data, sort_keys=True, allow_unicode=True)
            md_lines = ["---", yaml_frontmatter.strip(), "---\n"]
            
            for i, page in enumerate(ocr_result["pages"]):
                # Add Page Marker
                md_lines.append(f"## Page {i+1}\n\n")

                text = self._clean_page_markdown(page["markdown"])
                if text:
                    md_lines.append(text + "\n\n")
                
                tables_md = self._tables_to_md(page.get("tables", []))
                if tables_md:
                    md_lines.append(tables_md)
            
            md_content = "\n".join(md_lines).strip()
            
            date_str = metadata.get("Date", "unknown").replace("/", "-").replace(" ", "")
            fname = f"debate_{index:04d}_{date_str}.md"
            
            if self.graphrag_enabled and fname in self.existing_graphrag_files:
                print(f" ⏭️  Skipping {fname} - Already exists in GraphRAG.")
                # We skip re-uploading, and we shouldn't bump counters as full 'success' to prevent redundant progress skew.
                # However, since the script relies on returning a path and True for processed files, we return early
                return str(Path(self.md_dir) / fname), True

            path = Path(self.md_dir) / fname
            
            if not self.no_local_save:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(md_content)
                print(f" 💾 Saved Markdown: {path}")
            else:
                print(f" ⏭️  Skipping local save (--no_local)")

            if self.mongo_storage:
                mongo_id = self.mongo_storage.save_markdown(md_content, frontmatter_data)
                if mongo_id:
                    print(f" 🗳️  Stored in MongoDB with ID: {mongo_id}")
                    
            if self.graphrag_enabled:
                self.upload_to_graphrag(md_content, fname)
            
            self.stats["success"] += 1
            self.stats["tables_bordered"] += detection_stats['bordered']
            self.stats["tables_text_alignment"] += detection_stats['text_alignment']
            
            self.stats["total_processed"] += 1
            
            # Update and display year-wise progress
            date_keys = ["Date", "Debate Date", "Date of Debate", "Sitting Date"]
            for key in date_keys:
                if key in metadata:
                    parsed_date = self._parse_date(metadata[key])
                    if parsed_date:
                        year = parsed_date.year
                        self.year_progress[year] += 1
                        
                        # Show progress if we have expected counts
                        if year in self.expected_counts:
                            expected = self.expected_counts[year]
                            scraped = self.year_progress[year]
                            percentage = (scraped / expected * 100) if expected > 0 else 0
                            print(f" 📊 Year {year}: {scraped}/{expected} scraped ({percentage:.0f}%)")
                        break
            
            print(f"\n 📊 Overall: {self.stats['success']} success / {self.stats['failed']} failed / {self.stats['total_processed']} total")
            
            return str(path), True
        
        except Exception as e:
            # Log failure to file and console
            print(f" ❌ ERROR: {str(e)[:100]}...")
            self.log_failure(url, e, index)
            self.stats["failed"] += 1
            self.stats["total_processed"] += 1
            return None, None
        finally:
            session.close()
            gc.collect()
    
    def get_page_debate_links(self, page_url, page_num):
        session = self._get_session()
        try:
            print(f"\n{'─'*80}")
            print(f"📑 Fetching pagination page {page_num}...")
            r = session.get(page_url, timeout=30)
            r.raise_for_status()
            soup = BeautifulSoup(r.content, "html.parser")
            
            results = []
            table = soup.find("table", class_="table")
            if table:
                rows = table.find_all("tr")[1:] # Skip header
                for row in rows:
                    cells = row.find_all("td")
                    if len(cells) >= 2:
                        date_str = cells[0].get_text(strip=True)
                        link_tag = cells[1].find("a")
                        if link_tag and link_tag.get("href"):
                            results.append({
                                "url": urljoin(self.base_url, link_tag["href"]),
                                "date": self._parse_date(date_str)
                            })
            
            # Fallback if table parsing fails
            if not results:
                links = [
                    urljoin(self.base_url, a["href"])
                    for a in soup.find_all("a", string=re.compile("View", re.I))
                    if a.get("href")
                ]
                for url in links:
                    results.append({"url": url, "date": None})
            
            next_a = soup.find("a", string=re.compile(r"Next|»", re.I)) \
                     or soup.find("a", {"rel": "next"})
            next_url = urljoin(self.base_url, next_a["href"]) if next_a and next_a.get("href") else None
            
            print(f" ✓ Found {len(results)} debate links")
            if next_url:
                print(f"   Next page: {next_url}")
            return results, next_url
            
        except Exception as e:
            self.log_error("Failed to fetch page links", {"page_url": page_url, "page_num": page_num, "error": str(e)})
            print(f" ❌ Failed to fetch page: {str(e)[:60]}...")
            
            # Critical error check for pagination page
            err_str = str(e).lower()
            if "connection" in err_str or "timeout" in err_str:
                self.fatal_error(f"Pagination Network Error: {e}")
                
            return [], None
        finally:
            session.close()
    
    def process_local_pdf(self, pdf_path):
        print(f"\n{'='*80}")
        print(f"📄 Processing Local PDF: {pdf_path.name}")
        print(f"{'='*80}")
        
        try:
            with open(pdf_path, "rb") as f:
                pdf_bytes = BytesIO(f.read())
            
            pdf_bytes.seek(0)
            tables_meta, detection_stats, table_error = self.detect_tables(pdf_bytes)
            if table_error:
                print(f" ❌ Table detection failed: {table_error[:60]}...")
                return None, None
            
            pdf_bytes.seek(0)
            ocr_result = self.ocr_converter.convert_pdf_to_json(pdf_bytes, pdf_path.name)
            
            # Add tables to OCR pages
            for i, page in enumerate(ocr_result["pages"]):
                if i < len(tables_meta):
                    page["tables"] = tables_meta[i]
            
            # Build clean Markdown with minimal YAML frontmatter for RAG
            frontmatter_data = {
                "Filename": pdf_path.name
            }

            yaml_frontmatter = yaml.dump(frontmatter_data, sort_keys=True, allow_unicode=True)
            md_lines = ["---", yaml_frontmatter.strip(), "---\n"]
            
            for page in ocr_result["pages"]:
                text = self._clean_page_markdown(page["markdown"])
                if text:
                    md_lines.append(text + "\n\n")
                
                tables_md = self._tables_to_md(page.get("tables", []))
                if tables_md:
                    md_lines.append(tables_md)
            
            md_content = "\n".join(md_lines).strip()
            
            fname = f"local_{pdf_path.stem}.md"
            path = Path(self.md_dir) / fname
            
            with open(path, "w", encoding="utf-8") as f:
                f.write(md_content)
            print(f" 💾 Saved Markdown: {path}")

            if self.mongo_storage:
                mongo_id = self.mongo_storage.save_markdown(md_content, frontmatter_data)
                if mongo_id:
                    print(f" 🗳️  Stored in MongoDB with ID: {mongo_id}")
            
            self.stats["success"] += 1
            self.stats["tables_bordered"] += detection_stats['bordered']
            self.stats["tables_text_alignment"] += detection_stats['text_alignment']
            
            self.stats["total_processed"] += 1
            print(f"\n 📊 Stats: {self.stats['success']} success / {self.stats['failed']} failed / {self.stats['total_processed']} total")
            
            return str(path), True
        
        except Exception as e:
            self.log_error("Local PDF failed", {"pdf": str(pdf_path), "error": str(e)})
            self.stats["failed"] += 1
            self.stats["total_processed"] += 1
            print(f" ❌ ERROR: {str(e)[:80]}...")
            return None, None
    
    def scrape_and_save_local(self, n, start_date=None, end_date=None):
        # defaults if not provided
        if not start_date:
            start_date = date(1985, 1, 1)
        if not end_date:
            end_date = date(2025, 2, 11)

        log_data = self.load_ingestion_log()
        if hasattr(self, 'restart_scraping') and self.restart_scraping:
            print(" 🔄 Restart flag set - Ignoring ingestion log.")
            log_data = {}
        
        # Resume configuration
        start_url = log_data.get("next_url", "https://eparlib.sansad.in/handle/123456789/2963706?view_type=browse")
        page_num = log_data.get("last_page_num", 1)
        index = log_data.get("last_index", 1) + 1 # Start from next index
        
        # Determine starting year from log if available, else derive later
        current_year = log_data.get("last_year_processed")
        
        print("\n" + "="*80)
        print("🚀 LOK SABHA DEBATES SCRAPER WITH MISTRAL OCR → MARKDOWN")
        print("="*80)
        
        if log_data and "next_url" in log_data:
            print(f"🔄 RESUMING from log:")
            print(f"   Page: {page_num}")
            print(f"   Index: {index}")
            print(f"   Year: {current_year}")
            print(f"   URL: {start_url}")
        else:
            print(f"📍 Starting URL: {start_url}")

        print(f"📊 Records to process: {n}")
        print(f"📅 Date range: {start_date} to {end_date}")
        if self.graphrag_enabled:
             print(f"🧠 GraphRAG Upload: ENABLED ({self.graphrag_url})")
        print(f"💾 Output: {self.md_dir}/")
        print("="*80 + "\n")
        
        self.fetch_graphrag_existing()
        
        current_url = start_url
        processed_count = 0
        
        while current_url and not self.should_stop and processed_count < n:
            links, next_url = self.get_page_debate_links(current_url, page_num)
            
            # If get_page_debate_links fails (returns empty list when it shouldn't), it might be a network error.
            # However, the method currently catches exceptions and returns []. 
            # We need to escalate critical failures or trust the retry mechanism?
            # Creating a stricter session handling/error raising would be better but for now let's rely on empty check?
            # Actually, `get_page_debate_links` prints error but returns empty list.
            # If we get 0 links on a page that should have links, it is suspicious.
            # But let's assume if it returns [], we just proceed to next_url (which might be None).
            
            if not links and not next_url:
                 # If both are empty/None, likely a fetch failure or end of list.
                 # We can check specific error logs or just stop if we expected content.
                 pass

            for item in links:
                if self.should_stop or processed_count >= n:
                    break
                
                link = item["url"]
                item_date = item["date"]

                if item_date:
                    if item_date < start_date or item_date > end_date:
                        print(f" ⏭️  Date {item_date} out of range ({start_date} to {end_date}) - Skipping")
                        index += 1
                        continue

                try:
                    data, was_processed = self.scrape_debate_page(link, index, start_date, end_date)
                    
                    if was_processed:
                        processed_count += 1
                        
                        # Extract date to check for year change
                        match = re.search(r'_\d{4}_(\d{1,2}-[A-Za-z]{3}-(\d{4}))\.md$', str(data))
                        if match:
                            year = int(match.group(2))
                            
                            if current_year is not None and year != current_year:
                                print(f"\n⚠️ YEAR CHANGE DETECTED: {current_year} -> {year}")
                                print("   Completed processing for year", current_year)
                                
                                # Prompt user
                                while True:
                                    choice = input(f"   Do you want to continue processing year {year}? (y/n): ").strip().lower()
                                    if choice == 'y':
                                        print("   Resuming...")
                                        break
                                    elif choice == 'n':
                                        print("   Stopping as requested.")
                                        self.should_stop = True
                                        break
                            
                            current_year = year

                    # Update log after every item (safe) or every N items
                    log_entry = {
                        "next_url": current_url, # Still on this page until loop finishes
                        "last_page_num": page_num,
                        "last_index": index,
                        "last_year_processed": current_year,
                        "timestamp": datetime.now().isoformat(),
                        "processed_files": log_data.get("processed_files", []) + [str(data)]
                    }
                    self.save_ingestion_log(log_entry)
                    log_data = log_entry # Update local state
                    
                except Exception as e:
                    # Capture critical errors during processing (e.g. fatal API error)
                    # scrape_debate_page usually catches exceptions and returns None.
                    # We need to ensure CRITICAL errors bubble up if we want to stop.
                    # But if we modify scrape_debate_page to raise, we catch here.
                    self.save_ingestion_log({
                        "next_url": current_url, 
                        "last_page_num": page_num, 
                        "last_index": index,
                        "error": str(e)
                    })
                    self.fatal_error(f"Processing failed at index {index}: {e}")

                index += 1
                time.sleep(2.5)  # polite delay
                gc.collect()
            
            # End of page
            # Update log with next_url for resumption
            self.save_ingestion_log({
                "next_url": next_url,
                "last_page_num": page_num + 1,
                "last_index": index - 1,
                "last_year_processed": current_year,
                "timestamp": datetime.now().isoformat()
            })
            
            current_url = next_url
            page_num += 1
        
        print("\n" + "="*80)
        print("🎉 SCRAPING COMPLETE!")
        print("="*80)
        
        print(f"\n📊 Final Statistics:")
        print(f" • Processed: {self.stats['total_processed']}")
        print(f" • Success:  {self.stats['success']}")
        print(f" • Failed:   {self.stats['failed']}")
        print(f" • Tables detected:")
        print(f"    - Bordered:       {self.stats['tables_bordered']}")
        print(f"    - Text-aligned:   {self.stats['tables_text_alignment']}")
        
        # Show year-wise completion if we have expected counts  
        if self.expected_counts and self.year_progress:
            print(f"\n📅 Year-wise Completion:")
            sorted_years = sorted(self.year_progress.keys(), reverse=True)
            for year in sorted_years:
                scraped = self.year_progress[year]
                expected = self.expected_counts.get(year, scraped)
                percentage = (scraped / expected * 100) if expected > 0 else 0
                status = "✓" if scraped >= expected else "⏳"
                print(f"   {status} {year}: {scraped}/{expected} ({percentage:.0f}%)")
        
        print("="*80 + "\n")

def main():
    parser = argparse.ArgumentParser(description="Lok Sabha Debates → Markdown (web or local)")
    parser.add_argument("--n", type=int, help="Number of records to process (web mode)")
    parser.add_argument("--local", type=str, help="Local PDF file or folder path (overrides web mode)")
    parser.add_argument("--start_date", type=str, help="Start date (YYYY-MM-DD), default 1985-01-01")
    parser.add_argument("--end_date", type=str, help="End date (YYYY-MM-DD), default 2025-02-11")
    parser.add_argument("--mongo", action="store_true", help="Enable MongoDB storage")
    
    # Construct default URI from .env if available
    default_uri = "mongodb://localhost:27017/"
    env_user = os.getenv("DB_USERNAME")
    env_pwd = os.getenv("DB_PASSWORD")
    env_cluster = os.getenv("MONGO_CLUSTER")
    
    if env_user and env_pwd and env_cluster:
        # Assuming standard SRV connection string for Atlas
        default_uri = f"mongodb+srv://{env_user}:{env_pwd}@{env_cluster}/"
    
    parser.add_argument("--mongo_uri", type=str, default=default_uri, help="MongoDB URI (auto-filled from .env if present)")
    parser.add_argument("--mongo_db", type=str, default="LokVani", help="MongoDB database name")
    parser.add_argument("--mongo_collection", type=str, default="markdown_data", help="MongoDB collection name")
    parser.add_argument("--no_local", action="store_true", help="Do not save Markdown files locally")
    parser.add_argument("--restart", action="store_true", help="Ignore ingestion log and start from scratch")
    parser.add_argument("--drop_collection", action="store_true", help="Drop MongoDB collection before starting")
    parser.add_argument("--graphrag", action="store_true", help="Enable direct synchronous upload to GraphRAG")
    parser.add_argument("--graphrag_url", type=str, default="http://localhost:8080", help="GraphRAG API Base URL")
    args = parser.parse_args()
    
    start_date_val = None
    if args.start_date:
        try:
            start_date_val = datetime.strptime(args.start_date, "%Y-%m-%d").date()
        except ValueError:
            print("❌ Invalid --start_date: use YYYY-MM-DD")
            sys.exit(1)
            
    end_date_val = None
    if args.end_date:
        try:
            end_date_val = datetime.strptime(args.end_date, "%Y-%m-%d").date()
        except ValueError:
            print("❌ Invalid --end_date: use YYYY-MM-DD")
            sys.exit(1)

    scraper = LokSabhaDebatesScraper()
    if args.no_local:
        scraper.no_local_save = True

    if args.restart:
        scraper.restart_scraping = True
        
    if args.graphrag:
        scraper.graphrag_enabled = True
        scraper.graphrag_url = args.graphrag_url
        
    if args.mongo:
        scraper.mongo_storage = MongoStorage(uri=args.mongo_uri, db_name=args.mongo_db, collection_name=args.mongo_collection)
        
        if args.drop_collection:
            print(" ⚠️  WARNING: Dropping MongoDB collection as requested (--drop_collection)")
            scraper.mongo_storage.clear_collection()
            # Re-initialize collection (dropping it removes it, but accessing it via client[] lazy creates it)
            # Actually drop() removes the data. The object scraper.mongo_storage.collection remains valid for new inserts.
    
    if args.local:
        local_path = Path(args.local).resolve()
        if local_path.is_file() and local_path.suffix.lower() == '.pdf':
            print(f"Processing single local PDF: {local_path}")
            scraper.process_local_pdf(local_path)
        elif local_path.is_dir():
            print(f"Processing folder: {local_path}")
            pdf_files = sorted(local_path.rglob('*.pdf'))
            print(f"Found {len(pdf_files)} PDFs")
            for i, pdf in enumerate(pdf_files, 1):
                if scraper.should_stop:
                    break
                print(f"\n[{i}/{len(pdf_files)}]")
                scraper.process_local_pdf(pdf)
                time.sleep(1)  # small delay for API
        else:
            print("❌ Invalid --local: must be .pdf file or directory")
            sys.exit(1)
    else:
        if not args.n:
            print("❌ --n required for web mode")
            sys.exit(1)
        scraper.scrape_and_save_local(args.n, start_date=start_date_val, end_date=end_date_val)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        traceback.print_exc()
        sys.exit(1)