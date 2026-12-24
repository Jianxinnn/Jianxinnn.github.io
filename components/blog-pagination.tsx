"use client";

import Link from "next/link";
import { useLanguage } from "@/components/language-provider";
import { uiCopy } from "@/lib/i18n";

type BlogPaginationProps = {
  currentPage: number;
  totalPages: number;
};

function pageHref(page: number) {
  return page === 1 ? "/blog" : `/blog/p/${page}`;
}

export function BlogPagination({ currentPage, totalPages }: BlogPaginationProps) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].blog;

  if (totalPages <= 1) {
    return null;
  }

  return (
    <nav
      aria-label={lang === "zh" ? "博客分页" : "Blog pagination"}
      className="blog-pagination"
    >
      {currentPage > 1 ? (
        <Link href={pageHref(currentPage - 1)} prefetch={false}>
          {t.newer}
        </Link>
      ) : (
        <span aria-hidden="true">{t.newer}</span>
      )}
      <div>
        {Array.from({ length: totalPages }, (_, index) => index + 1).map((page) => (
          <Link
            aria-current={page === currentPage ? "page" : undefined}
            href={pageHref(page)}
            key={page}
            prefetch={false}
          >
            {page}
          </Link>
        ))}
      </div>
      {currentPage < totalPages ? (
        <Link href={pageHref(currentPage + 1)} prefetch={false}>
          {t.older}
        </Link>
      ) : (
        <span aria-hidden="true">{t.older}</span>
      )}
    </nav>
  );
}
