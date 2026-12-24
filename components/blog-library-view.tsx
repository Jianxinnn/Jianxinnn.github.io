import Link from "next/link";
import { BlogList } from "@/components/blog-list";
import { BlogPagination } from "@/components/blog-pagination";
import { BlogSearch } from "@/components/blog-search";
import {
  getBlogArchive,
  getBlogCategories,
  getBlogSourceStats,
  getBlogTags,
  listedBlogPosts,
  type BlogPost
} from "@/content/blog/posts";
import { formatDate } from "@/lib/content";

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
  const archive = getBlogArchive();
  const categories = getBlogCategories();
  const sourceStats = getBlogSourceStats();
  const tags = getBlogTags();

  return (
    <div className="blog-page blog-library-page">
      <header className="blog-library-header">
        <div>
          <p className="eyebrow">Blog</p>
          <h1>
            {currentPage === 1
              ? "Technical explainers, notes & translations"
              : `Writing archive · Page ${currentPage}`}
          </h1>
          <p className="blog-library-meta">
            <span>{listedBlogPosts.length} posts</span>
            <span aria-hidden="true">·</span>
            <span>{categories.length} categories</span>
            {latestDate ? (
              <>
                <span aria-hidden="true">·</span>
                <span>Updated {formatDate(latestDate)}</span>
              </>
            ) : null}
          </p>
        </div>
        {currentPage > 1 ? (
          <Link className="back-link" href="/blog" prefetch={false}>
            First page
          </Link>
        ) : null}
      </header>

      <BlogSearch />

      <div className="blog-library-layout">
        <div className="blog-library-main">
          <section aria-labelledby="all-posts">
            <div className="section-heading">
              <h2 id="all-posts">
                {currentPage === 1
                  ? "All posts"
                  : `Page ${currentPage} of ${totalPages}`}
              </h2>
              <Link href="/blog/archive" prefetch={false}>
                Archive
              </Link>
            </div>
            <BlogList posts={posts} />
            <BlogPagination currentPage={currentPage} totalPages={totalPages} />
          </section>
        </div>

        <aside className="blog-library-rail" aria-label="Blog filters">
          {categories.length ? (
            <section className="blog-rail-block">
              <h2>Categories</h2>
              <nav>
                {categories.map((category) => (
                  <Link
                    href={`/blog/categories/${category.slug}`}
                    key={category.slug}
                    prefetch={false}
                  >
                    <span>{category.label}</span>
                    <span>{category.count}</span>
                  </Link>
                ))}
              </nav>
            </section>
          ) : null}

          {tags.length ? (
            <section className="blog-rail-block">
              <h2>Tags</h2>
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
              <h2>Sources</h2>
              <div className="blog-source-stats">
                {sourceStats.map((item) => (
                  <Link
                    href={`/blog/sources/${item.status}`}
                    key={item.status}
                    prefetch={false}
                  >
                    <span>{item.label}</span>
                    <span>{item.count}</span>
                  </Link>
                ))}
              </div>
            </section>
          ) : null}

          {archive.length ? (
            <section className="blog-rail-block">
              <h2>Years</h2>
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
