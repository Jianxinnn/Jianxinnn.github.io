import type { Metadata } from "next";
import { BlogLibraryView } from "@/components/blog-library-view";
import { getBlogPage } from "@/content/blog/posts";

export const metadata: Metadata = {
  title: "Blog",
  description: "Technical explainers, research systems, translations, and build logs.",
  alternates: {
    canonical: "/blog/"
  }
};

export default function BlogPage() {
  const page = getBlogPage(1);

  return (
    <BlogLibraryView
      currentPage={page.currentPage}
      latestDate={page.posts[0]?.date}
      posts={page.posts}
      totalPages={page.totalPages}
    />
  );
}
