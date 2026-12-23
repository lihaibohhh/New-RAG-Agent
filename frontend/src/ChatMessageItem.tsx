import { memo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import type { ChatMessage } from "./types";

const MARKDOWN_PLUGINS = [remarkGfm];

/** 历史消息保持对象引用不变时，复用已解析的 Markdown。 */
export const ChatMessageItem = memo(function ChatMessageItem({ message }: { message: ChatMessage }) {
  return (
    <article className={`message ${message.role}`}>
      <div className="message-avatar">
        {message.role === "user" ? "你" : message.role === "assistant" ? "研" : "系"}
      </div>
      <div className="message-body">
        <div className="message-meta">
          {message.role === "user"
            ? "你"
            : message.role === "assistant"
              ? "Research Agent"
              : message.role === "tool"
                ? "工具记录"
                : "系统"}
          {message.pending && <span className="thinking">生成中</span>}
        </div>
        <div className={message.failed ? "message-error" : "message-content"}>
          {message.role === "assistant" && message.content ? (
            <ReactMarkdown remarkPlugins={MARKDOWN_PLUGINS}>
              {message.content}
            </ReactMarkdown>
          ) : (
            message.content || (message.pending ? "正在组织答案…" : "")
          )}
          {message.pending && message.content && <span className="cursor" />}
        </div>
      </div>
    </article>
  );
});
