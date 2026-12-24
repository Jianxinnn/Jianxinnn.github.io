import { notFound } from "next/navigation";
import { BlogSourceView } from "@/components/page-views";
import {
  getBlogSourceStats,
  getBlogSourceStatus,
  getPostsBySourceStatus
} from "@/content/blog/posts";
import type { BlogSourceStatus } from "@/content/blog/posts";

type BlogSourcePageProps = {
  params: Promise<{
    source: string;
  }>;
};

export const dynamicParams = false;

export function generateStaticParams() {
  return getBlogSourceStats().map((source) => ({
    source: source.status
  }));
}

export async function generateMetadata({ params }: BlogSourcePageProps) {
  const { source } = await params;
  const currentSource = getBlogSourceStatus(source);

  return {
    title: currentSource ? `Blog: ${currentSource.title}` : "Blog"
  };
}

export default async function BlogSourcePage({ params }: BlogSourcePageProps) {
  const { source } = await params;
  const currentSource = getBlogSourceStatus(source);

  if (!currentSource) {
    notFound();
  }

  const posts = getPostsBySourceStatus(currentSource.status as BlogSourceStatus);

  if (posts.length === 0) {
    notFound();
  }

  return (
    <BlogSourceView
      description={currentSource.description}
      posts={posts}
      status={currentSource.status}
      title={currentSource.title}
    />
  );
}
