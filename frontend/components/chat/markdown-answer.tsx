"use client";

import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";

const CITE_PREFIX = "#cite-";

/**
 * Turn "[Source 2]" into a markdown link "[2](#cite-2)" — only for numbers that
 * really exist — so the custom `a` renderer below can show it as a clickable chip.
 * react-markdown never renders raw HTML, so model output can't inject markup.
 */
function linkCitations(text: string, validNumbers: Set<number>): string {
  return text.replace(/\[Source (\d+)\]/g, (match, n: string) =>
    validNumbers.has(Number(n)) ? `[${n}](${CITE_PREFIX}${n})` : match,
  );
}

export function MarkdownAnswer({
  content,
  sourceNumbers,
  onCitationClick,
}: {
  content: string;
  sourceNumbers: number[];
  onCitationClick: (n: number) => void;
}) {
  const components: Components = {
    a: ({ href, children }) => {
      if (href?.startsWith(CITE_PREFIX)) {
        const n = Number(href.slice(CITE_PREFIX.length));
        return (
          <button
            type="button"
            onClick={() => onCitationClick(n)}
            className="mx-0.5 inline-flex h-5 min-w-5 -translate-y-px items-center justify-center rounded-md bg-primary/10 px-1.5 align-middle text-[11px] font-semibold text-primary transition-colors hover:bg-primary hover:text-primary-foreground"
            aria-label={`Show source ${n}`}
          >
            {children}
          </button>
        );
      }
      return (
        <a href={href} target="_blank" rel="noreferrer" className="text-primary underline underline-offset-2">
          {children}
        </a>
      );
    },
    p: ({ children }) => <p className="leading-relaxed [&:not(:last-child)]:mb-3">{children}</p>,
    ul: ({ children }) => <ul className="mb-3 list-disc space-y-1 pl-5 last:mb-0">{children}</ul>,
    ol: ({ children }) => <ol className="mb-3 list-decimal space-y-1 pl-5 last:mb-0">{children}</ol>,
    strong: ({ children }) => <strong className="font-semibold">{children}</strong>,
    code: ({ children }) => <code className="rounded bg-muted px-1 py-0.5 font-mono text-[0.85em]">{children}</code>,
    h1: ({ children }) => <h3 className="mb-2 font-semibold">{children}</h3>,
    h2: ({ children }) => <h3 className="mb-2 font-semibold">{children}</h3>,
    h3: ({ children }) => <h4 className="mb-2 font-semibold">{children}</h4>,
    table: ({ children }) => <div className="mb-3 overflow-x-auto"><table className="w-full text-sm">{children}</table></div>,
    th: ({ children }) => <th className="border-b px-2 py-1 text-left font-medium">{children}</th>,
    td: ({ children }) => <td className="border-b px-2 py-1">{children}</td>,
  };

  return (
    <div className="text-sm">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {linkCitations(content, new Set(sourceNumbers))}
      </ReactMarkdown>
    </div>
  );
}
