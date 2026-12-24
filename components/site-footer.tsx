"use client";

import Link from "next/link";
import { useLanguage } from "@/components/language-provider";
import { profile } from "@/content/profile";
import { uiCopy } from "@/lib/i18n";

export function SiteFooter() {
  const year = new Date().getUTCFullYear();
  const { lang } = useLanguage();
  const displayName = uiCopy[lang].name;
  const t = uiCopy[lang].footer;

  return (
    <footer className="site-footer">
      <div className="footer-inner">
        <p>© {year} {displayName}</p>
        <div className="footer-links">
          <Link href="/about" prefetch={false}>{t.about}</Link>
          <Link href="/projects" prefetch={false}>{t.projects}</Link>
          <Link href="/blog" prefetch={false}>{t.blog}</Link>
          <Link href="/notes" prefetch={false}>{t.notes}</Link>
          <Link href="/readings" prefetch={false}>{t.readings}</Link>
          <Link href="/archive" prefetch={false}>{t.archive}</Link>
          <a href="/rss.xml">{t.rss}</a>
          <a href={`mailto:${profile.email}`}>{t.contact}</a>
        </div>
      </div>
    </footer>
  );
}
