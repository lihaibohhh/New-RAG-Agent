import { useState } from "react";

interface SessionIdentityProps {
  sessionId: string;
  title: string;
  onRename: (title: string) => void;
}

export function SessionIdentity({ sessionId, title, onRename }: SessionIdentityProps) {
  const [isEditing, setIsEditing] = useState(false);
  const [draftTitle, setDraftTitle] = useState(title);
  const [copyStatus, setCopyStatus] = useState("");

  const copySessionId = async () => {
    try {
      await navigator.clipboard.writeText(sessionId);
      setCopyStatus("已复制");
    } catch {
      setCopyStatus("复制失败，请选择编号手动复制。");
    }
  };

  return (
    <div className="session-identity">
      <p className="eyebrow">EVIDENCE-BASED RESEARCH</p>
      {isEditing ? (
        <form
          className="session-rename"
          onSubmit={(event) => {
            event.preventDefault();
            const nextTitle = draftTitle.trim();
            if (!nextTitle) return;
            onRename(nextTitle);
            setIsEditing(false);
          }}
        >
          <input
            aria-label="会话别称"
            autoFocus
            maxLength={64}
            onChange={(event) => setDraftTitle(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Escape") {
                event.preventDefault();
                setIsEditing(false);
              }
            }}
            required
            value={draftTitle}
          />
          <button className="session-action" disabled={!draftTitle.trim()} type="submit">
            保存
          </button>
          <button className="session-action" onClick={() => setIsEditing(false)} type="button">
            取消
          </button>
        </form>
      ) : (
        <div className="session-title-row">
          <h1 title={title}>{title}</h1>
          <button
            className="session-action"
            onClick={() => {
              setDraftTitle(title);
              setIsEditing(true);
            }}
            type="button"
          >
            重命名
          </button>
        </div>
      )}
      <div className="session-id-row">
        <span>session_id</span>
        <code>{sessionId}</code>
        <button className="session-action" onClick={() => void copySessionId()} type="button">
          复制
        </button>
      </div>
      <span className="session-copy-status" role="status">{copyStatus}</span>
    </div>
  );
}
