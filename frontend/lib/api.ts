/**
 * Typed client for the FastAPI backend.
 *
 * Every request goes through `request()`, which turns the backend's error
 * envelope `{"error": {code, message, request_id, details}}` into an `ApiError`.
 * Components never parse responses or errors themselves.
 */
import type {
  ApiErrorBody,
  ChatResponse,
  ChunkList,
  ConversationDetail,
  ConversationSummary,
  DashboardStats,
  DocumentItem,
  HealthResponse,
  RetrievalSettings,
  SettingsResponse,
} from "@/types/api";

export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000/api").replace(/\/$/, "");

/** Mirrors backend MAX_UPLOAD_SIZE_MB; the backend is the real guard (413), this only gives instant feedback. */
export const MAX_UPLOAD_MB = 25;
export const SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".pptx", ".xlsx", ".txt"] as const;

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly code: string,
    public readonly status: number,
    public readonly details: unknown = null,
    public readonly requestId: string | null = null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/** Friendlier wording for some codes; everything else uses the backend's message. */
const FRIENDLY: Record<string, string> = {
  NETWORK_ERROR: "Can't reach the backend. Is it running on " + API_BASE_URL + "?",
  INTERNAL_ERROR: "Something went wrong on the server. Please try again.",
};

export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return FRIENDLY[error.code] ?? error.message;
  if (error instanceof Error) return error.message;
  return "Unexpected error.";
}

async function parseError(response: Response): Promise<ApiError> {
  try {
    const body = (await response.json()) as ApiErrorBody;
    const { code, message, details, request_id } = body.error;
    return new ApiError(message, code, response.status, details, request_id);
  } catch {
    return new ApiError(`Request failed (${response.status})`, "HTTP_ERROR", response.status);
  }
}

/**
 * The demo login expired (or was never done): go to the login page and come
 * back here afterwards. Only the protected deployment ever answers UNAUTHORIZED.
 */
function redirectIfLoggedOut(error: ApiError): ApiError {
  if (error.code === "UNAUTHORIZED" && typeof window !== "undefined" && window.location.pathname !== "/login") {
    // A full page load on purpose: in production the server (Caddy) decides who may see pages.
    // eslint-disable-next-line @next/next/no-location-assign-relative-destination
    window.location.assign(`/login?next=${encodeURIComponent(window.location.pathname)}`);
  }
  return error;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: init?.body && !(init.body instanceof FormData) ? { "Content-Type": "application/json", ...init.headers } : init?.headers,
    });
  } catch {
    throw new ApiError(FRIENDLY.NETWORK_ERROR, "NETWORK_ERROR", 0);
  }
  if (!response.ok) throw redirectIfLoggedOut(await parseError(response));
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

const json = (body: unknown): RequestInit => ({ body: JSON.stringify(body) });

/**
 * Upload with progress. `fetch` can't report upload progress, so this one
 * request uses XMLHttpRequest.
 */
function uploadDocument(file: File, onProgress?: (percent: number) => void): Promise<DocumentItem> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE_URL}/documents/upload`);
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress?.(Math.round((event.loaded / event.total) * 100));
    };
    xhr.onload = () => {
      let body: unknown = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* non-JSON body */
      }
      if (xhr.status >= 200 && xhr.status < 300) return resolve(body as DocumentItem);
      const error = (body as ApiErrorBody | null)?.error;
      reject(
        redirectIfLoggedOut(
          error
            ? new ApiError(error.message, error.code, xhr.status, error.details, error.request_id)
            : new ApiError(`Upload failed (${xhr.status})`, "HTTP_ERROR", xhr.status),
        ),
      );
    };
    xhr.onerror = () => reject(new ApiError(FRIENDLY.NETWORK_ERROR, "NETWORK_ERROR", 0));
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

export const api = {
  health: () => request<HealthResponse>("/health"),

  // Demo login (only enforced when the backend has DEMO_PASSWORD set)
  login: (password: string) => request<void>("/auth/login", { method: "POST", ...json({ password }) }),
  authCheck: () => request<void>("/auth/check"),

  // Documents
  listDocuments: () => request<DocumentItem[]>("/documents"),
  stats: () => request<DashboardStats>("/documents/stats"),
  uploadDocument,
  deleteDocument: (id: string) => request<void>(`/documents/${id}`, { method: "DELETE" }),
  reprocessDocument: (id: string) => request<DocumentItem>(`/documents/${id}/reprocess`, { method: "POST" }),
  listChunks: (id: string, offset = 0, limit = 20) =>
    request<ChunkList>(`/documents/${id}/chunks?offset=${offset}&limit=${limit}&include_embedding=true`),

  // Settings
  getSettings: () => request<SettingsResponse>("/settings"),
  updateSettings: (changes: Partial<RetrievalSettings>) => request<SettingsResponse>("/settings", { method: "PUT", ...json(changes) }),
  resetSettings: () => request<SettingsResponse>("/settings/reset", { method: "POST" }),

  // Chat
  ask: (question: string, conversationId: string | null, documentIds: string[] | null) =>
    request<ChatResponse>("/chat", {
      method: "POST",
      ...json({ question, conversation_id: conversationId, document_ids: documentIds?.length ? documentIds : null }),
    }),
  retry: (conversationId: string, messageId: string) =>
    request<ChatResponse>(`/chat/${conversationId}/messages/${messageId}/retry`, { method: "POST" }),
  listConversations: () => request<ConversationSummary[]>("/chat/history"),
  getConversation: (id: string) => request<ConversationDetail>(`/chat/${id}`),
  deleteConversation: (id: string) => request<void>(`/chat/${id}`, { method: "DELETE" }),
  suggestions: (documentIds: string[]) => {
    const query = documentIds.map((id) => `document_ids=${encodeURIComponent(id)}`).join("&");
    return request<{ suggestions: string[] }>(`/chat/suggestions${query ? `?${query}` : ""}`);
  },
};
