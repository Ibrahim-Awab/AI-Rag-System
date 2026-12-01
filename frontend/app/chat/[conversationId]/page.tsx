import type { Metadata } from "next";

import { ChatView } from "@/components/chat/chat-view";

export const metadata: Metadata = { title: "AI Chat" };

export default async function ConversationPage({ params }: PageProps<"/chat/[conversationId]">) {
  const { conversationId } = await params;
  // key: a different conversation gets a fresh view (state doesn't leak between conversations).
  return <ChatView key={conversationId} conversationId={conversationId} />;
}
