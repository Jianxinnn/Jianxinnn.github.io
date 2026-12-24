import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { BlogLibraryView } from "@/components/blog-library-view";
import { getBlogPage } from "@/content/blog/posts";

type BlogPageProps = {
  params: Promise<{
    page: string;
  }>;
};

export const dynamicParams = false;

export function generateStaticParams() {
  const { totalPages } = getBlogPage(1);

  return Array.from({ length: Math.max(1, totalPages - 1) }, (_, index) => ({
    page: String(index + 2)
  }));
}

export async function generateMetadata({ params }: BlogPageProps): Promise<Metadata> {
  const { page } = await params;
  const pageNumber = Number(page);
  const { totalPages } = getBlogPage(1);

  return {
    title: `Blog · Page ${page}`,
    alternates: {
      canonical: `/blog/p/${page}/`
    },
    ...(pageNumber > totalPages ? { robots: { follow: false, index: false } } : {})
  };
}

export default async function PaginatedBlogPage({ params }: BlogPageProps) {
  const pageNumber = Number((await params).page);

  if (!Number.isInteger(pageNumber) || pageNumber < 2) {
    notFound();
  }

  const firstPage = getBlogPage(1);

  if (pageNumber > firstPage.totalPages) {
    return (
      <div className="blog-page">
        <header className="blog-index-header">
          <p className="eyebrow">Blog</p>
          <h1>No posts on this page.</h1>
          <p>This page is outside the current archive.</p>
          <Link className="back-link" href="/blog">
            First page
          </Link>
        </header>
      </div>
    );
  }

  const page = getBlogPage(pageNumber);

  return (
    <BlogLibraryView
      currentPage={page.currentPage}
      latestDate={firstPage.posts[0]?.date}
      posts={page.posts}
      totalPages={page.totalPages}
    />
  );
}
