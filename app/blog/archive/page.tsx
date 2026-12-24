import type { Metadata } from "next";
import { BlogArchiveView } from "@/components/page-views";
import { getBlogArchiveByMonth } from "@/content/blog/posts";

export const metadata: Metadata = {
  title: "Blog Archive",
  description: "All long-form posts organized by year and month.",
  alternates: {
    canonical: "/blog/archive/"
  }
};

export default function BlogArchivePage() {
  const archive = getBlogArchiveByMonth();

  return <BlogArchiveView archive={archive} />;
}
