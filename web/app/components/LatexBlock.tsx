"use client";

import katex from "katex";
import { useMemo } from "react";

type LatexBlockProps = {
  tex: string;
  displayMode?: boolean;
  className?: string;
};

export function LatexBlock({
  tex,
  displayMode = true,
  className = "",
}: LatexBlockProps) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, {
        displayMode,
        throwOnError: false,
        strict: "ignore",
      });
    } catch {
      return "";
    }
  }, [tex, displayMode]);

  if (!html) {
    return (
      <div
        className={`overflow-x-auto font-mono text-xs text-[#f4f0eb] ${className}`}
      >
        {tex}
      </div>
    );
  }

  if (!displayMode) {
    return (
      <span
        className={`inline-block align-middle text-[#f4f0eb] [&_.katex]:text-[0.95em] [&_.katex]:text-[#f4f0eb] ${className}`}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }

  return (
    <div
      className={`overflow-x-auto overflow-y-hidden py-1 text-[#f4f0eb] [&_.katex]:text-[#f4f0eb] [&_.katex-display]:my-1.5 ${className}`}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
