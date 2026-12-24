import { notFound } from "next/navigation";
import { BlogCategoryView } from "@/components/page-views";
import { getBlogCategories, getPostsByCategorySlug } from "@/content/blog/posts";

type BlogCategoryPageProps = {
  params: Promise<{
    category: string;
  }>;
};

export const dynamicParams = false;

export function generateStaticParams() {
  return getBlogCategories().map((category) => ({
    category: category.slug
  }));
}

export async function generateMetadata({ params }: BlogCategoryPageProps) {
  const { category } = await params;
  const currentCategory = getBlogCategories().find((item) => item.slug === category);

  return {
    title: currentCategory ? `Blog: ${currentCategory.label}` : "Blog"
  };
}

export default async function BlogCategoryPage({ params }: BlogCategoryPageProps) {
  const { category } = await params;
  const currentCategory = getBlogCategories().find((item) => item.slug === category);
  const posts = getPostsByCategorySlug(category);

  if (!currentCategory || posts.length === 0) {
    notFound();
  }

  return (
    <BlogCategoryView
      description={currentCategory.description}
      label={currentCategory.label}
      posts={posts}
    />
  );
}
