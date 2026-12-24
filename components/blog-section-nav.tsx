"use client";

import type { MouseEvent } from "react";
import { useEffect, useRef, useState } from "react";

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
    document.querySelector<HTMLElement>(".site-header")?.getBoundingClientRect().height ?? 64;

  return headerHeight + 34;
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
  const [headings, setHeadings] = useState<Heading[]>([]);
  const [activeId, setActiveId] = useState<string>();
  const [open, setOpen] = useState(false);
  const panelRef = useRef<HTMLElement>(null);
  const shellRef = useRef<HTMLElement>(null);

  useEffect(() => {
    const rebuild = () => {
      const root = document.querySelector(targetSelector);

      if (!root) {
        setHeadings([]);
        return;
      }

      const usedIds = new Set<string>();
      const nextHeadings = Array.from(root.querySelectorAll("h1, h2, h3"))
        .map((element) => {
          // Skip headings inside hidden panels (e.g. inactive bilingual tab)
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

  // Accurate active-heading tracking for both downward and upward scrolling
  useEffect(() => {
    if (!headings.length) {
      return;
    }

    let frame = 0;

    const syncActiveHeading = () => {
      window.cancelAnimationFrame(frame);
      frame = window.requestAnimationFrame(() => {
        const anchorLine = Math.max(getScrollOffset() + 12, window.innerHeight * 0.28);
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
    if (!open) {
      return;
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
      }
    };

    const onPointerDown = (event: PointerEvent) => {
      if (shellRef.current && !shellRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };

    document.addEventListener("keydown", onKeyDown);
    document.addEventListener("pointerdown", onPointerDown);

    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("pointerdown", onPointerDown);
    };
  }, [open]);

  useEffect(() => {
    const panel = panelRef.current;
    const activeLink = panel?.querySelector<HTMLElement>('a[aria-current="location"]');

    if (!panel || !activeLink) {
      return;
    }

    panel.scrollTop =
      activeLink.offsetTop - panel.clientHeight / 2 + activeLink.clientHeight / 2;
  }, [activeId, headings.length]);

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

    // On narrow screens close drawer after navigating so it does not cover text
    if (window.innerWidth <= 900) {
      setOpen(false);
    }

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
  const headingLabel = title ?? (hasChinese ? "目录" : "Contents");

  return (
    <aside
      className={`section-nav-shell${open ? " is-open" : ""}`}
      aria-label="Article sections"
      onBlur={(event) => {
        if (!shellRef.current?.contains(event.relatedTarget as Node | null)) {
          setOpen(false);
        }
      }}
      onFocus={() => setOpen(true)}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      ref={shellRef}
    >
      <nav className="section-nav-panel" id="article-section-nav" ref={panelRef}>
        <div className="section-nav-heading">
          <p>{headingLabel}</p>
          <span>{headings.length}</span>
        </div>
        {headings.map((heading) => (
          <a
            aria-label={heading.text}
            aria-current={activeId === heading.id ? "location" : undefined}
            className={`section-nav-depth-${Math.min(heading.depth, 3)}`}
            href={`#${heading.id}`}
            key={heading.id}
            onClick={(event) => handleHeadingClick(event, heading.id)}
            title={heading.text}
          >
            <span aria-hidden="true" className="section-nav-marker" />
            <span className="section-nav-label">{heading.text}</span>
          </a>
        ))}
      </nav>
    </aside>
  );
}
