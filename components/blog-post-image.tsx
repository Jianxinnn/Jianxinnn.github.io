type BlogPostImageProps = {
  alt?: string;
  className: string;
  height: number;
  priority?: boolean;
  src: string;
  width: number;
};

export function BlogPostImage({
  alt = "",
  className,
  height,
  priority = false,
  src,
  width
}: BlogPostImageProps) {
  return (
    <img
      alt={alt}
      className={className}
      decoding="async"
      fetchPriority={priority ? "high" : undefined}
      height={height}
      loading={priority ? "eager" : "lazy"}
      src={src}
      width={width}
    />
  );
}
