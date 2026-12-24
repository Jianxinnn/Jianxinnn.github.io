"use client";

import { Search, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useLanguage } from "@/components/language-provider";
import { SmartLink } from "@/components/smart-link";
import { blogConfig } from "@/content/blog/config";
import { blogPosts } from "@/content/blog/posts";
import { uiCopy } from "@/lib/i18n";

type PagefindResult = {
  data: () => Promise<{
    excerpt: string;
    meta: {
      title?: string;
    };
    url: string;
  }>;
};

type PagefindModule = {
  init?: () => Promise<void>;
  search: (
    query: string,
    options?: {
      filters?: Record<string, string | string[]>;
    }
  ) => Promise<{
    results: PagefindResult[];
  }>;
};

type SearchResult = {
  excerpt: string;
  isStaticHtml: boolean;
  title: string;
  url: string;
};

const htmlPostPaths = new Set(
  blogPosts.filter((post) => post.sourceType === "html").map((post) => post.href)
);

function normalizePathname(url: string) {
  try {
    const pathname = new URL(url, window.location.origin).pathname;
    return pathname.endsWith("/") ? pathname : `${pathname}/`;
  } catch {
    return url;
  }
}

function isBlogPostUrl(url: string) {
  const pathname = normalizePathname(url);

  return (
    pathname.startsWith("/blog/") &&
    !pathname.startsWith("/blog/archive/") &&
    !pathname.startsWith("/blog/categories/") &&
    !pathname.startsWith("/blog/p/") &&
    !pathname.startsWith("/blog/sources/") &&
    !pathname.startsWith("/blog/tags/")
  );
}

function hasEnoughQueryLength(trimmed: string) {
  if (/[\u3400-\u9fff]/.test(trimmed)) {
    return trimmed.length >= 1;
  }

  return trimmed.length >= 2;
}

let pagefindPromise: Promise<PagefindModule> | null = null;

function loadPagefind(): Promise<PagefindModule> {
  if (!pagefindPromise) {
    const pagefindPath = "/pagefind/pagefind.js";
    pagefindPromise = (
      import(/* webpackIgnore: true */ pagefindPath) as Promise<PagefindModule>
    )
      .then(async (mod) => {
        if (typeof mod.init === "function") {
          await mod.init();
        }
        return mod;
      })
      .catch((error) => {
        pagefindPromise = null;
        throw error;
      });
  }

  return pagefindPromise;
}

export function BlogSearch() {
  const { lang } = useLanguage();
  const t = uiCopy[lang].blog;
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SearchResult[]>([]);
  const [status, setStatus] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const trimmed = query.trim();

    if (!hasEnoughQueryLength(trimmed)) {
      setResults([]);
      setStatus("idle");
      return;
    }

    let cancelled = false;
    const timeout = window.setTimeout(async () => {
      setStatus("loading");

      try {
        const pagefind = await loadPagefind();
        let search = await pagefind.search(trimmed, {
          filters: { section: "blog" }
        });

        if (search.results.length === 0) {
          search = await pagefind.search(trimmed);
        }

        const nextResults = await Promise.all(
          search.results.slice(0, blogConfig.searchResultLimit * 3).map(async (result) => {
            const data = await result.data();
            const normalized = normalizePathname(data.url);

            return {
              excerpt: data.excerpt,
              isStaticHtml: htmlPostPaths.has(normalized),
              title: data.meta.title ?? data.url,
              url: data.url
            };
          })
        );

        if (!cancelled) {
          setResults(
            nextResults
              .filter((result) => isBlogPostUrl(result.url))
              .slice(0, blogConfig.searchResultLimit)
          );
          setStatus("ready");
        }
      } catch {
        if (!cancelled) {
          setResults([]);
          setStatus("error");
        }
      }
    }, 180);

    return () => {
      cancelled = true;
      window.clearTimeout(timeout);
    };
  }, [query]);

  return (
    <section className="blog-search" aria-label={t.searchAria}>
      <div className="blog-search-field">
        <Search aria-hidden="true" className="blog-search-icon" size={16} strokeWidth={2} />
        <input
          aria-label={t.searchAria}
          onChange={(event) => setQuery(event.target.value)}
          onFocus={() => void loadPagefind().catch(() => undefined)}
          onKeyDown={(event) => {
            if (event.key === "Escape" && query) {
              setQuery("");
            }
          }}
          placeholder={t.searchPlaceholder}
          ref={inputRef}
          type="search"
          value={query}
        />
        {query ? (
          <button
            aria-label={t.clearSearch}
            className="blog-search-clear"
            onClick={() => {
              setQuery("");
              inputRef.current?.focus();
            }}
            type="button"
          >
            <X aria-hidden="true" size={15} strokeWidth={2} />
          </button>
        ) : null}
      </div>

      <div aria-live="polite">
        {status === "loading" ? (
          <p className="blog-search-status">{t.searching}</p>
        ) : null}

        {status === "ready" && results.length > 0 ? (
          <div
            className="blog-search-results"
            role="region"
            aria-label={lang === "zh" ? "搜索结果" : "Search results"}
          >
            {results.map((result) => (
              <SmartLink
                href={result.url}
                isStaticHtml={result.isStaticHtml}
                key={result.url}
                prefetch={false}
              >
                <strong>{result.title}</strong>
                <span dangerouslySetInnerHTML={{ __html: result.excerpt }} />
              </SmartLink>
            ))}
          </div>
        ) : null}

        {status === "ready" && results.length === 0 ? (
          <p className="blog-search-empty">{t.noResults}</p>
        ) : null}

        {status === "error" ? (
          <p className="blog-search-empty">{t.searchUnavailable}</p>
        ) : null}
      </div>
    </section>
  );
}
