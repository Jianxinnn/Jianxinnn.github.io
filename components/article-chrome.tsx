"use client";

import { ArrowLeft, ArrowRight, ArrowUp, Check, Link2, Lock, X } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";
import { BlogSourceMark } from "@/components/blog-source-mark";
import { BlogTags } from "@/components/blog-tags";
import { SmartLink } from "@/components/smart-link";
import type { BlogPostSource } from "@/content/blog/types";
import { profile } from "@/content/profile";
import { formatDate } from "@/lib/content";

export type ArticleNavItem = {
  date: string;
  href: string;
  isStaticHtml?: boolean;
  title: string;
};

type ArticleHeaderProps = {
  backHref: string;
  backLabel: string;
  badge?: string;
  category?: string;
  date: string;
  isProtected?: boolean;
  linkedTags?: boolean;
  readingTime: string;
  source?: BlogPostSource;
  summary: string;
  tags?: string[];
  title: string;
  updated?: string;
};

type ArticleFooterProps = {
  backHref: string;
  backLabel: string;
  next?: ArticleNavItem;
  prev?: ArticleNavItem;
  sourceNote?: string;
};

export function CopyLinkButton({ className = "" }: { className?: string }) {
  const [copied, setCopied] = useState(false);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard failures in restricted contexts
    }
  }

  return (
    <button
      aria-label="Copy article link"
      className={["article-copy-btn", copied ? "is-copied" : "", className]
        .filter(Boolean)
        .join(" ")}
      onClick={() => void handleCopy()}
      type="button"
    >
      {copied ? (
        <>
          <Check aria-hidden="true" size={14} strokeWidth={2.2} />
          <span>Copied</span>
        </>
      ) : (
        <>
          <Link2 aria-hidden="true" size={14} strokeWidth={2} />
          <span>Copy link</span>
        </>
      )}
    </button>
  );
}

export function ArticleHeader({
  backHref,
  backLabel,
  badge,
  category,
  date,
  isProtected = false,
  linkedTags = true,
  readingTime,
  source,
  summary,
  tags,
  title,
  updated
}: ArticleHeaderProps) {
  return (
    <header className="article-hero">
      <div className="article-hero-top">
        <div className="article-breadcrumb">
          <Link className="back-link" href={backHref}>
            {backLabel}
          </Link>
          {category ? (
            <>
              <span aria-hidden="true" className="article-sep">/</span>
              <span className="article-category-label">{category}</span>
            </>
          ) : null}
          {badge || isProtected ? (
            <span className="blog-badge">
              {isProtected ? <Lock aria-hidden="true" size={11} strokeWidth={2.2} /> : null}
              {badge ?? "Protected"}
            </span>
          ) : null}
        </div>
        <CopyLinkButton />
      </div>

      <h1 className="article-title">{title}</h1>
      <p className="article-summary">{summary}</p>

      <div className="article-byline">
        <Link className="article-author" href="/about">
          <img
            alt={profile.name}
            className="article-author-avatar"
            height={28}
            src={profile.assets.avatar}
            width={28}
          />
          <span>
            {source?.status === "translation"
              ? `${profile.name} (译)`
              : profile.name}
          </span>
        </Link>
        <span aria-hidden="true" className="article-dot">·</span>
        <time dateTime={date}>{formatDate(date)}</time>
        <span aria-hidden="true" className="article-dot">·</span>
        <span>{readingTime}</span>
        {updated && updated.slice(0, 10) !== date ? (
          <>
            <span aria-hidden="true" className="article-dot">·</span>
            <span>Updated {formatDate(updated)}</span>
          </>
        ) : null}
      </div>

      {source && source.status !== "original" ? (
        <div className="article-source-banner">
          <BlogSourceMark source={source} variant="article" />
        </div>
      ) : null}

      {tags?.length ? (
        <div className="article-hero-tags">
          <BlogTags linked={linkedTags} tags={tags} />
        </div>
      ) : null}
    </header>
  );
}

export function ArticleFooter({
  backHref,
  backLabel,
  next,
  prev,
  sourceNote
}: ArticleFooterProps) {
  function scrollToTop() {
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  return (
    <footer className="article-footer" data-pagefind-ignore>
      {sourceNote ? (
        <div className="article-colophon">
          <span className="article-colophon-label">Note</span>
          <p>{sourceNote}</p>
        </div>
      ) : null}

      {prev || next ? (
        <nav aria-label="Adjacent articles" className="article-pager">
          {prev ? (
            <SmartLink
              className="article-pager-card is-prev"
              href={prev.href}
              isStaticHtml={prev.isStaticHtml}
              prefetch={false}
            >
              <span className="article-pager-dir">
                <ArrowLeft aria-hidden="true" size={13} strokeWidth={2} />
                Newer
              </span>
              <strong>{prev.title}</strong>
              <time dateTime={prev.date}>{formatDate(prev.date)}</time>
            </SmartLink>
          ) : (
            <div className="article-pager-spacer" />
          )}
          {next ? (
            <SmartLink
              className="article-pager-card is-next"
              href={next.href}
              isStaticHtml={next.isStaticHtml}
              prefetch={false}
            >
              <span className="article-pager-dir">
                Older
                <ArrowRight aria-hidden="true" size={13} strokeWidth={2} />
              </span>
              <strong>{next.title}</strong>
              <time dateTime={next.date}>{formatDate(next.date)}</time>
            </SmartLink>
          ) : (
            <div className="article-pager-spacer" />
          )}
        </nav>
      ) : null}

      <div className="article-footer-bar">
        <Link className="back-link" href={backHref}>
          All {backLabel}
        </Link>
        <div className="article-footer-actions">
          <CopyLinkButton />
          <button className="article-top-btn" onClick={scrollToTop} type="button">
            <ArrowUp aria-hidden="true" size={14} strokeWidth={2} />
            <span>Top</span>
          </button>
        </div>
      </div>
    </footer>
  );
}

/**
 * Progressive enhancements for all article bodies:
 * 1. Click-to-zoom lightbox on figures/images
 * 2. One-click copy button on <pre> code blocks
 */
export function ArticleEnhancer({ targetSelector = ".mdx-body" }: { targetSelector?: string }) {
  const [lightbox, setLightbox] = useState<{ alt: string; src: string } | null>(null);

  useEffect(() => {
    const attachCodeCopyButtons = () => {
      const root = document.querySelector(targetSelector);
      if (!root) return;

      for (const pre of Array.from(root.querySelectorAll<HTMLPreElement>("pre"))) {
        if (pre.dataset.copyEnhanced === "true") continue;
        pre.dataset.copyEnhanced = "true";
        pre.classList.add("article-code-block");

        const button = document.createElement("button");
        button.type = "button";
        button.className = "code-copy-btn";
        button.textContent = "Copy";
        button.setAttribute("aria-label", "Copy code block");
        button.addEventListener("click", async () => {
          const text = pre.querySelector("code")?.textContent ?? pre.textContent ?? "";
          try {
            await navigator.clipboard.writeText(text.replace(/^Copy|^Copied/, "").trim());
            button.textContent = "Copied";
            button.classList.add("is-copied");
            window.setTimeout(() => {
              button.textContent = "Copy";
              button.classList.remove("is-copied");
            }, 1600);
          } catch {
            // Ignore clipboard failure
          }
        });
        pre.appendChild(button);
      }
    };

    const handleClick = (event: MouseEvent) => {
      const target = event.target as HTMLElement | null;
      if (!target || target.tagName !== "IMG") return;

      const root = document.querySelector(targetSelector);
      if (!root || !root.contains(target)) return;
      if (target.closest("a")) return;

      const img = target as HTMLImageElement;
      if (img.naturalWidth < 120 && img.naturalHeight < 120) return;

      setLightbox({
        src: img.currentSrc || img.src,
        alt: img.alt || ""
      });
    };

    attachCodeCopyButtons();
    document.addEventListener("click", handleClick);
    window.addEventListener("article-content-change", attachCodeCopyButtons);

    return () => {
      document.removeEventListener("click", handleClick);
      window.removeEventListener("article-content-change", attachCodeCopyButtons);
    };
  }, [targetSelector]);

  useEffect(() => {
    if (!lightbox) return;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setLightbox(null);
      }
    };

    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [lightbox]);

  if (!lightbox) {
    return null;
  }

  return (
    <div
      aria-label="Expanded figure view"
      aria-modal="true"
      className="article-lightbox"
      onClick={() => setLightbox(null)}
      role="dialog"
    >
      <button
        aria-label="Close image preview"
        className="article-lightbox-close"
        onClick={() => setLightbox(null)}
        type="button"
      >
        <X aria-hidden="true" size={20} strokeWidth={2} />
      </button>
      <figure
        className="article-lightbox-stage"
        onClick={(event) => event.stopPropagation()}
      >
        <img alt={lightbox.alt} src={lightbox.src} />
        {lightbox.alt ? <figcaption>{lightbox.alt}</figcaption> : null}
      </figure>
    </div>
  );
}
