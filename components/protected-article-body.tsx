"use client";

import { useEffect, useRef } from "react";
import ReactMarkdown, { defaultUrlTransform } from "react-markdown";
import rehypeRaw from "rehype-raw";
import rehypeSanitize, { defaultSchema } from "rehype-sanitize";
import remarkGfm from "remark-gfm";
import { renderMathInElement } from "@/lib/math";

type ProtectedArticleBodyProps = {
  markdown: string;
};

const safeSanitizeSchema = {
  ...defaultSchema,
  tagNames: [
    ...(defaultSchema.tagNames ?? []),
    "details",
    "figcaption",
    "figure",
    "mark",
    "summary"
  ],
  attributes: {
    ...defaultSchema.attributes,
    "*": [...(defaultSchema.attributes?.["*"] ?? []), "className", "id"],
    img: [
      ...(defaultSchema.attributes?.img ?? []),
      "decoding",
      "height",
      "loading",
      "src",
      "width"
    ]
  },
  protocols: {
    ...defaultSchema.protocols,
    src: ["http", "https", "data"]
  }
};

function protectedUrlTransform(url: string, key: string) {
  if (key === "src" && /^data:image\/(?:png|jpe?g|webp|gif);base64,/i.test(url)) {
    return url;
  }

  return defaultUrlTransform(url);
}

export function ProtectedArticleBody({ markdown }: ProtectedArticleBodyProps) {
  const articleBodyRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const root = articleBodyRef.current;

    if (!root) {
      return;
    }

    renderMathInElement(root);

    const frame = window.requestAnimationFrame(() => {
      window.dispatchEvent(new Event("article-content-change"));
    });

    return () => window.cancelAnimationFrame(frame);
  }, [markdown]);

  return (
    <div className="mdx-body protected-article-body" ref={articleBodyRef}>
      <ReactMarkdown
        components={{
          img: ({ node: _node, alt = "", ...props }) => (
            <img {...props} alt={alt} decoding="async" loading="lazy" />
          ),
          table: ({ node: _node, children, ...props }) => (
            <div className="table-scroll-wrap">
              <table {...props}>{children}</table>
            </div>
          )
        }}
        rehypePlugins={[rehypeRaw, [rehypeSanitize, safeSanitizeSchema]]}
        remarkPlugins={[remarkGfm]}
        urlTransform={protectedUrlTransform}
      >
        {markdown}
      </ReactMarkdown>
    </div>
  );
}
