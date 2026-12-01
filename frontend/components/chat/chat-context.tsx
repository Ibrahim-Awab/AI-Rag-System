"use client";

import { createContext, useCallback, useContext, useRef, type ReactNode } from "react";

import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import type { ConversationDetail, ConversationSummary } from "@/types/api";

interface ChatContextValue {
  conversations: ConversationSummary[] | undefined;
  loadingConversations: boolean;
  conversationsError: unknown;
  reloadConversations: () => Promise<unknown>;
  /** Hand a freshly created conversation to the page we navigate to, so it renders without refetch flicker. */
  rememberConversation: (detail: ConversationDetail) => void;
  takeRememberedConversation: (id: string) => ConversationDetail | undefined;
}

const ChatContext = createContext<ChatContextValue | null>(null);

export function ChatProvider({ children }: { children: ReactNode }) {
  const { data, loading, error, reload } = useApi(() => api.listConversations(), []);
  const remembered = useRef(new Map<string, ConversationDetail>());

  const rememberConversation = useCallback((detail: ConversationDetail) => {
    remembered.current.set(detail.id, detail);
  }, []);
  const takeRememberedConversation = useCallback((id: string) => {
    const detail = remembered.current.get(id);
    remembered.current.delete(id);
    return detail;
  }, []);

  return (
    <ChatContext.Provider
      value={{
        conversations: data,
        loadingConversations: loading,
        conversationsError: error,
        reloadConversations: reload,
        rememberConversation,
        takeRememberedConversation,
      }}
    >
      {children}
    </ChatContext.Provider>
  );
}

export function useChatContext(): ChatContextValue {
  const value = useContext(ChatContext);
  if (!value) throw new Error("useChatContext must be used inside <ChatProvider>");
  return value;
}
