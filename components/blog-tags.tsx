import Link from "next/link";
import { slugifyTag } from "@/content/blog/posts";

type BlogTagsProps = {
  linked?: boolean;
  tags?: string[];
};

export function BlogTags({ linked = true, tags }: BlogTagsProps) {
  if (!tags?.length) {
    return null;
  }

  return (
    <div className="blog-tags" aria-label="Tags">
      {tags.map((tag) =>
        linked ? (
          <Link href={`/blog/tags/${slugifyTag(tag)}`} key={tag} prefetch={false}>
            {tag}
          </Link>
        ) : (
          <span key={tag}>{tag}</span>
        )
      )}
    </div>
  );
}
