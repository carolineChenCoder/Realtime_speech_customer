export type DocumentParseStatus = "uploaded" | "indexed" | "extracted" | "failed";

export interface DocumentRecord {
  id: string;
  hotel_code: string;
  document_name: string;
  document_type: string;
  source_type: string;
  parse_status: DocumentParseStatus;
  size_bytes: number;
  content_preview: string;
  draft_count: number;
  created_at: string;
}

export interface DocumentListResponse {
  items: DocumentRecord[];
  total: number;
}

export interface DocumentContentRecord {
  document_id: string;
  hotel_code: string;
  document_name: string;
  content: string;
  is_edited: boolean;
}

export interface DocumentChunkTagRecord {
  chunk_id: string;
  hotel_code: string;
  document_id: string;
  document_name: string;
  chunk_index: number;
  content_preview: string;
  auto_tags: string[];
  llm_tags: string[];
  manual_tags: string[];
  effective_tags: string[];
}

export interface DocumentChunkTagListResponse {
  items: DocumentChunkTagRecord[];
  total: number;
}

export type DocumentChunkTagDeleteSource = "auto" | "llm" | "manual" | "effective";

export interface DocumentChunkTagLlmLabelResponse {
  document_id: string;
  total_chunks: number;
  updated_chunks: number;
  failed_chunks: number;
  items: DocumentChunkTagRecord[];
}
