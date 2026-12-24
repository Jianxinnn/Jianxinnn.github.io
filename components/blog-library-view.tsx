"use client";

import Link from "next/link";
import { BlogList } from "@/components/blog-list";
import { BlogPagination } from "@/components/blog-pagination";
import { BlogSearch } from "@/components/blog-search";
import { useLanguage } from "@/components/language-provider";
import {
  getBlogArchive,
  getBlogCategories,
  getBlogSourceStats,
  getBlogTags,
  listedBlogPosts,
  type BlogPost
} from "@/content/blog/posts";
import {
  formatDateLocalized,
  translateCategory,
  translateSourceStatus,
  uiCopy
} from "@/lib/i18n";

type BlogLibraryViewProps = {
  currentPage: number;
  latestDate?: string;
  posts: BlogPost[];
  totalPages: number;
};

export function BlogLibraryView({
  currentPage,
  latestDate,
  posts,
  totalPages
}: BlogLibraryViewProps) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].blog;
  const archive = getBlogArchive();
  const categories = getBlogCategories();
  const sourceStats = getBlogSourceStats();
  const tags = getBlogTags();

  return (
    <div className="blog-page blog-library-page">
      <header className="blog-library-header">
        <div>
          <p className="eyebrow">{t.eyebrow}</p>
          <h1>
            {currentPage === 1 ? t.title : t.archivePageTitle(currentPage)}
          </h1>
          <p className="blog-library-meta">
            <span>{t.postsCount(listedBlogPosts.length)}</span>
            <span aria-hidden="true">·</span>
            <span>{t.categoriesCount(categories.length)}</span>
            {latestDate ? (
              <>
                <span aria-hidden="true">·</span>
                <span>
                  {t.updatedPrefix} {formatDateLocalized(latestDate, lang)}
                </span>
              </>
            ) : null}
          </p>
        </div>
        {currentPage > 1 ? (
          <Link className="back-link" href="/blog" prefetch={false}>
            {t.firstPage}
          </Link>
        ) : null}
      </header>

      <BlogSearch />

      <div className="blog-library-layout">
        <div className="blog-library-main">
          <section aria-labelledby="all-posts">
            <div className="section-heading">
              <h2 id="all-posts">
                {currentPage === 1 ? t.allPosts : t.pageOf(currentPage, totalPages)}
              </h2>
              <Link href="/blog/archive" prefetch={false}>
                {t.archive}
              </Link>
            </div>
            <BlogList posts={posts} />
            <BlogPagination currentPage={currentPage} totalPages={totalPages} />
          </section>
        </div>

        <aside
          className="blog-library-rail"
          aria-label={lang === "zh" ? "博客筛选" : "Blog filters"}
        >
          {categories.length ? (
            <section className="blog-rail-block">
              <h2>{t.categories}</h2>
              <nav>
                {categories.map((category) => (
                  <Link
                    href={`/blog/categories/${category.slug}`}
                    key={category.slug}
                    prefetch={false}
                  >
                    <span>{translateCategory(category.label, lang)}</span>
                    <span>{category.count}</span>
                  </Link>
                ))}
              </nav>
            </section>
          ) : null}

          {tags.length ? (
            <section className="blog-rail-block">
              <h2>{t.tags}</h2>
              <nav className="blog-tag-cloud">
                {tags.map((tag) => (
                  <Link href={`/blog/tags/${tag.slug}`} key={tag.slug} prefetch={false}>
                    <span>{tag.label}</span>
                    <span className="blog-tag-count">{tag.count}</span>
                  </Link>
                ))}
              </nav>
            </section>
          ) : null}

          {sourceStats.length ? (
            <section className="blog-rail-block">
              <h2>{t.sources}</h2>
              <div className="blog-source-stats">
                {sourceStats.map((item) => (
                  <Link
                    href={`/blog/sources/${item.status}`}
                    key={item.status}
                    prefetch={false}
                  >
                    <span>
                      {translateSourceStatus(item.status, item.label, lang)}
                    </span>
                    <span>{item.count}</span>
                  </Link>
                ))}
              </div>
            </section>
          ) : null}

          {archive.length ? (
            <section className="blog-rail-block">
              <h2>{t.years}</h2>
              <nav>
                {archive.map((group) => (
                  <Link
                    href={`/blog/archive#year-${group.year}`}
                    key={group.year}
                    prefetch={false}
                  >
                    <span>{group.year}</span>
                    <span>{group.posts.length}</span>
                  </Link>
                ))}
              </nav>
            </section>
          ) : null}
        </aside>
      </div>
    </div>
  );
}
