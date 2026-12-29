import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import "highlight.js/styles/github.css";
import "./App.css";

const API = "http://localhost:8080/api/v3/chat/stream";

type Citation = { path: string; filename: string; chunk_index: number };
type Message = {
  role: "user" | "assistant";
  text: string;
  citations?: Citation[];
  tools?: string[];
};

function ToolTrace({ names }: { names: string[] }) {
  return (
    <div className="tools">
      <span className="tools-label">Tools used</span>
      {names.map((n, i) => (
        <span key={i} className="tool-chip">
          {n}
        </span>
      ))}
    </div>
  );
}

function Citations({ items }: { items: Citation[] }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="citations">
      <button className="pill" onClick={() => setOpen(!open)}>
        {open ? "▾" : "▸"} {items.length} source{items.length === 1 ? "" : "s"}
      </button>

      {open && (
        <ul className="sources">
          {items.map((c, i) => (
            <li key={i}>
              <code>{c.filename}</code> <span className="chunk">chunk {c.chunk_index}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const [error, setError] = useState<string | null>(null);

  const lastQuestion = useRef<string | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, status]);

  async function ask(question: string) {
    setError(null);
    setBusy(true);
    lastQuestion.current = question;
    setMessages((m) => [...m, { role: "user", text: question }, { role: "assistant", text: "" }]);

    try {
      const response = await fetch(API, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, session_id: sessionId }),
      });

      if (!response.ok) throw new Error(`Server returned ${response.status}`);

      const reader = response.body!.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() ?? "";

        for (const block of blocks) {
          const lines = block.split("\n");
          const eventLine = lines.find((l) => l.startsWith("event: "));
          const dataLine = lines.find((l) => l.startsWith("data: "));
          if (!eventLine || !dataLine) continue;

          const event = eventLine.slice(7);
          const data = JSON.parse(dataLine.slice(6));

          if (event === "start") {
            setSessionId(data.session_id);
          } else if (event === "tool") {
            setStatus(`Running ${data.name.replace(/_/g, " ")}…`);
          } else if (event === "token") {
            setStatus("");
            setMessages((m) => {
              const next = [...m];
              const last = next[next.length - 1];
              next[next.length - 1] = { ...last, text: last.text + data.text };
              return next;
            });
          } else if (event === "done") {
            setMessages((m) => {
              const next = [...m];
              const last = next[next.length - 1];
              next[next.length - 1] = {
                ...last,
                citations: data.citations ?? [],
                tools: data.tool_trace ?? [],
              };
              return next;
            });
          } else if (event === "error") {
            throw new Error(data.message);
          }
        }
      }
    } catch (err) {
      console.error("stream failed", err);
      setError("The copilot is unavailable right now. Please try again.");
    } finally {
      setBusy(false);
      setStatus("");
    }
  }

  function send() {
    const question = input.trim();
    if (!question || busy) return;
    setInput("");
    ask(question);
  }

  function retry() {
    const question = lastQuestion.current;
    if (!question || busy) return;
    setMessages((m) => m.slice(0, -2));
    ask(question);
  }

  function newChat() {
    setMessages([]);
    setSessionId(null);
    setError(null);
    setStatus("");
    lastQuestion.current = null;
  }

  return (
    <div className="app">
      <header className="header">
        <h1>Internal Engineering Copilot</h1>
        <button className="ghost" onClick={newChat} disabled={busy}>
          New chat
        </button>
      </header>

      <main className="thread">
        {messages.length === 0 && (
          <p className="empty">Ask about your internal docs — API specs, ADRs, runbooks.</p>
        )}

        {messages.map((m, i) => (
          <div key={i} className={`msg ${m.role}`}>
            <div className="bubble">
              {m.role === "assistant" ? (
                m.text ? (
                  <Markdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeHighlight]}>
                    {m.text}
                  </Markdown>
                ) : (
                  busy && <span className="dots">…</span>
                )
              ) : (
                m.text
              )}

              {m.tools && m.tools.length > 0 && <ToolTrace names={m.tools} />}
              {m.citations && m.citations.length > 0 && <Citations items={m.citations} />}
            </div>
          </div>
        ))}

        {status && <p className="status">{status}</p>}

        {error && (
          <div className="banner">
            <span>{error}</span>
            <button onClick={retry} disabled={busy}>
              Retry
            </button>
          </div>
        )}

        <div ref={bottom} />
      </main>

      <footer className="composer">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
          placeholder="Ask a question"
          disabled={busy}
        />
        <button onClick={send} disabled={busy || !input.trim()}>
          Send
        </button>
      </footer>
    </div>
  );
}