import Link from "next/link";

export default function NotFound() {
  return (
    <div className="not-found-page">
      <p className="eyebrow">404</p>
      <h1>Page not found</h1>
      <p>
        The page you requested does not exist or may have moved. You can jump back
        to the main index or browse recent posts.
      </p>
      <div className="not-found-actions">
        <Link className="not-found-primary" href="/">
          Home
        </Link>
        <Link href="/blog">Blog</Link>
        <Link href="/notes">Notes</Link>
        <Link href="/archive">Archive</Link>
      </div>
    </div>
  );
}
