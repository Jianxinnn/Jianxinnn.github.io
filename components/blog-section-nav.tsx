"use client";

import { ArrowUp, List, X } from "lucide-react";
import type { MouseEvent } from "react";
import { useEffect, useRef, useState } from "react";
import { useLanguage } from "@/components/language-provider";
import { uiCopy } from "@/lib/i18n";

type Heading = {
  depth: number;
  id: string;
  text: string;
};

type BlogSectionNavProps = {
  targetSelector?: string;
  title?: string;
};

function slugifyHeading(value: string) {
  return value
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9\u3400-\u9fff]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

function getScrollOffset() {
  const headerHeight =
    document.querySelector<HTMLElement>(".site-header")?.getBoundingClientRect().height ?? 60;

  return headerHeight + 28;
}

function scrollWindowTo(top: number, behavior: ScrollBehavior) {
  if (behavior === "smooth") {
    window.scrollTo({ behavior, top });
    return;
  }

  const html = document.documentElement;
  const previousScrollBehavior = html.style.scrollBehavior;

  html.style.scrollBehavior = "auto";
  window.scrollTo({ behavior: "auto", top });
  window.requestAnimationFrame(() => {
    html.style.scrollBehavior = previousScrollBehavior;
  });
}

export function BlogSectionNav({
  targetSelector = ".mdx-body",
  title
}: BlogSectionNavProps) {
  const { lang } = useLanguage();
  const [headings, setHeadings] = useState<Heading[]>([]);
  const [activeId, setActiveId] = useState<string>();
  const [drawerOpen, setDrawerOpen] = useState(false);
  const railListRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const rebuild = () => {
      const root = document.querySelector(targetSelector);

      if (!root) {
        setHeadings([]);
        return;
      }

      const usedIds = new Set<string>();
      const nextHeadings = Array.from(root.querySelectorAll("h2, h3"))
        .map((element) => {
          if (element.closest("[hidden]")) {
            return undefined;
          }

          const text = element.textContent?.trim() ?? "";
          if (!text) {
            return undefined;
          }

          const baseId = element.id || slugifyHeading(text) || "section";
          let id = baseId;
          let suffix = 2;

          while (usedIds.has(id)) {
            id = `${baseId}-${suffix}`;
            suffix += 1;
          }

          usedIds.add(id);
          if (element.id !== id) {
            element.id = id;
          }

          return {
            depth: Number(element.tagName.slice(1)),
            id,
            text
          };
        })
        .filter(Boolean) as Heading[];

      setHeadings(nextHeadings);
      setActiveId((current) =>
        nextHeadings.some((heading) => heading.id === current) ? current : nextHeadings[0]?.id
      );
    };

    rebuild();
    window.addEventListener("article-content-change", rebuild);

    return () => {
      window.removeEventListener("article-content-change", rebuild);
    };
  }, [targetSelector]);

  useEffect(() => {
    if (!headings.length) {
      return;
    }

    let frame = 0;

    const syncActiveHeading = () => {
      window.cancelAnimationFrame(frame);
      frame = window.requestAnimationFrame(() => {
        const anchorLine = Math.max(getScrollOffset() + 14, window.innerHeight * 0.24);
        let nextActiveId = headings[0]?.id;

        for (const heading of headings) {
          const element = document.getElementById(heading.id);
          if (!element) {
            continue;
          }
          if (element.getBoundingClientRect().top <= anchorLine) {
            nextActiveId = heading.id;
          } else {
            break;
          }
        }

        if (nextActiveId) {
          setActiveId(nextActiveId);
        }
      });
    };

    syncActiveHeading();
    window.addEventListener("scroll", syncActiveHeading, { passive: true });
    window.addEventListener("resize", syncActiveHeading);

    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("scroll", syncActiveHeading);
      window.removeEventListener("resize", syncActiveHeading);
    };
  }, [headings]);

  useEffect(() => {
    if (!drawerOpen) {
      return;
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setDrawerOpen(false);
      }
    };

    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [drawerOpen]);

  useEffect(() => {
    const container = railListRef.current;
    const activeLink = container?.querySelector<HTMLElement>('a[aria-current="location"]');

    if (!container || !activeLink) {
      return;
    }

    const top = activeLink.offsetTop;
    const bottom = top + activeLink.offsetHeight;
    if (top < container.scrollTop || bottom > container.scrollTop + container.clientHeight) {
      container.scrollTop = Math.max(0, top - container.clientHeight / 2);
    }
  }, [activeId]);

  const handleHeadingClick = (event: MouseEvent<HTMLAnchorElement>, id: string) => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.button !== 0) {
      return;
    }

    const target = document.getElementById(id);
    if (!target) {
      return;
    }

    event.preventDefault();
    setActiveId(id);
    setDrawerOpen(false);

    const top = Math.max(0, target.getBoundingClientRect().top + window.scrollY - getScrollOffset());
    const distance = Math.abs(window.scrollY - top);
    const encodedHash = `#${encodeURIComponent(id)}`;

    window.history.pushState(null, "", encodedHash);
    scrollWindowTo(top, distance > window.innerHeight * 3 ? "auto" : "smooth");
  };

  if (!headings.length) {
    return null;
  }

  const hasChinese = headings.some((heading) => /[\u3400-\u9fff]/.test(heading.text));
  const useZhLabels = lang === "zh" || hasChinese;
  const headingLabel = title ?? (useZhLabels ? uiCopy.zh.article.onThisPage : uiCopy.en.article.onThisPage);
  const backToTopLabel = useZhLabels ? uiCopy.zh.article.backToTop : uiCopy.en.article.backToTop;

  const renderLinks = () =>
    headings.map((heading) => (
      <a
        aria-current={activeId === heading.id ? "location" : undefined}
        className={`article-toc-link depth-${Math.min(heading.depth, 3)}`}
        href={`#${heading.id}`}
        key={heading.id}
        onClick={(event) => handleHeadingClick(event, heading.id)}
        title={heading.text}
      >
        {heading.text}
      </a>
    ));

  return (
    <>
      {/* Desktop right sticky editorial outline */}
      <aside aria-label="Article outline" className="article-toc-rail" data-pagefind-ignore>
        <div className="article-toc-sticky">
          <div className="article-toc-header">
            <span>{headingLabel}</span>
            <span className="article-toc-count">{headings.length}</span>
          </div>
          <nav className="article-toc-list" ref={railListRef}>
            {renderLinks()}
          </nav>
          <button
            className="article-toc-top"
            onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}
            type="button"
          >
            <ArrowUp aria-hidden="true" size={13} strokeWidth={2} />
            <span>{backToTopLabel}</span>
          </button>
        </div>
      </aside>

      {/* Compact floating button + drawer for narrow screens & side-by-side bilingual mode */}
      <button
        aria-controls="article-toc-drawer"
        aria-expanded={drawerOpen}
        aria-label={headingLabel}
        className="article-toc-fab"
        data-pagefind-ignore
        onClick={() => setDrawerOpen((value) => !value)}
        type="button"
      >
        <List aria-hidden="true" size={15} strokeWidth={2.2} />
        <span>{headingLabel}</span>
      </button>

      {drawerOpen ? (
        <div
          className="article-toc-backdrop"
          data-pagefind-ignore
          onClick={() => setDrawerOpen(false)}
        >
          <aside
            aria-label="Article outline"
            className="article-toc-drawer"
            id="article-toc-drawer"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="article-toc-drawer-head">
              <span>{headingLabel}</span>
              <button
                aria-label="Close outline"
                onClick={() => setDrawerOpen(false)}
                type="button"
              >
                <X aria-hidden="true" size={17} strokeWidth={2} />
              </button>
            </div>
            <nav className="article-toc-drawer-list">{renderLinks()}</nav>
          </aside>
        </div>
      ) : null}
    </>
  );
}
