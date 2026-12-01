/**
 * TypeScript mirrors of the backend's Pydantic schemas (backend/app/models/schemas.py).
 * Keep the two in sync: these types are the contract between frontend and backend.
 */

// --- Errors --------------------------------------------------------------------------
export interface ApiErrorBody {
  error: { code: string; message: string; request_id: string | null; details: unknown };
}

// --- Health ----------------------------------------------------------------------------
export type ComponentStatus = "ok" | "error" | "configured" | "not_configured" | "loaded" | "not_loaded";
export interface HealthResponse {
  status: "ok" | "degraded";
  version: string;
  environment: string;
  components: Record<string, ComponentStatus>;
}

// --- Documents --------------------------------------------------------------------------
export type DocumentStatus = "processing" | "ready" | "failed";
export type FileType = "pdf" | "docx" | "pptx" | "xlsx" | "txt";

export interface DocumentItem {
  id: string;
  filename: string;
  file_type: FileType;
  size_bytes: number;
  status: DocumentStatus;
  chunk_count: number;
  page_count: number | null;
  chunk_size: number | null;
  chunk_overlap: number | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface ChunkItem {
  id: string;
  chunk_index: number;
  page_number: number | null;
  section_title: string | null;
  char_count: number;
  text: string;
  embedding_dimensions: number | null;
  embedding_preview: number[] | null;
}

export interface ChunkList {
  document_id: string;
  total: number;
  offset: number;
  limit: number;
  chunks: ChunkItem[];
}

export interface ActivityItem {
  kind: "document_ready" | "document_failed" | "document_processing" | "conversation";
  title: string;
  detail: string | null;
  timestamp: string;
  document_id: string | null;
  conversation_id: string | null;
}

export interface DashboardStats {
  total_documents: number;
  ready_documents: number;
  processing_documents: number;
  failed_documents: number;
  total_chunks: number;
  total_conversations: number;
  recent_activity: ActivityItem[];
}

// --- Settings ----------------------------------------------------------------------------
export interface RetrievalSettings {
  chunk_size: number;
  chunk_overlap: number;
  top_k: number;
  similarity_threshold: number;
  max_context_tokens: number;
  chat_history_turns: number;
}

export interface SettingsResponse {
  retrieval: RetrievalSettings;
  defaults: RetrievalSettings;
  embedding: {
    model_name: string;
    device: string;
    loaded: boolean;
    dimensions: number | null;
    max_seq_length: number | null;
  };
  llm: { provider: string; model: string; configured: boolean };
}

// --- Chat ----------------------------------------------------------------------------------
export interface SourceCitation {
  source_number: number;
  cited: boolean;
  label: string;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number | null;
  section_title: string | null;
  similarity: number;
  excerpt: string;
  document_deleted: boolean;
}

export interface RetrievalCandidate {
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number | null;
  section_title: string | null;
  similarity: number;
  above_threshold: boolean;
  text: string;
}

export interface RetrievalInfo {
  retrieval_query: string;
  top_k: number;
  similarity_threshold: number;
  candidates_found: number;
  candidates_above_threshold: number;
  context_tokens: number;
  dropped_duplicates: number;
  llm_called: boolean;
  candidates: RetrievalCandidate[];
}

export interface UsageInfo {
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  latency_ms: number;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
  sources: SourceCitation[];
  retrieval: RetrievalInfo | null;
  usage: UsageInfo | null;
  document_filter: string[] | null;
  error: string | null;
}

export interface ChatResponse {
  conversation_id: string;
  conversation_title: string;
  user_message: Message;
  message: Message;
}

export interface ConversationSummary {
  id: string;
  title: string;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ConversationDetail {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: Message[];
}
