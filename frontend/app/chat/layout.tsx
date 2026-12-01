import { ChatProvider } from "@/components/chat/chat-context";
import { ConversationList } from "@/components/chat/conversation-list";

/**
 * Shared by /chat and /chat/[conversationId]: the conversation list lives
 * here, so switching conversations doesn't reload it.
 */
export default function ChatLayout({ children }: LayoutProps<"/chat">) {
  return (
    <ChatProvider>
      <div className="flex h-full">
        <aside className="hidden w-72 shrink-0 border-r bg-muted/20 lg:block">
          <ConversationList />
        </aside>
        <div className="flex min-w-0 flex-1 flex-col">{children}</div>
      </div>
    </ChatProvider>
  );
}
