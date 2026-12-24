import { notFound } from "next/navigation";
import { BlogTagView } from "@/components/page-views";
import { getBlogTags, getPostsByTagSlug } from "@/content/blog/posts";

type BlogTagPageProps = {
  params: Promise<{
    tag: string;
  }>;
};

export const dynamicParams = false;

export function generateStaticParams() {
  return getBlogTags().map((tag) => ({
    tag: tag.slug
  }));
}

export async function generateMetadata({ params }: BlogTagPageProps) {
  const { tag } = await params;
  const currentTag = getBlogTags().find((item) => item.slug === tag);

  return {
    title: currentTag ? `Blog: ${currentTag.label}` : "Blog"
  };
}

export default async function BlogTagPage({ params }: BlogTagPageProps) {
  const { tag } = await params;
  const currentTag = getBlogTags().find((item) => item.slug === tag);
  const posts = getPostsByTagSlug(tag);

  if (!currentTag || posts.length === 0) {
    notFound();
  }

  return (
    <BlogTagView
      count={currentTag.count}
      label={currentTag.label}
      posts={posts}
    />
  );
}
