import { renderTexToHtml } from "@/lib/math";

type MathBlockProps = {
  className?: string;
  numbered?: boolean;
  tex: string;
};

type MathInlineProps = {
  className?: string;
  tex: string;
};

export function MathBlock({ className, numbered = true, tex }: MathBlockProps) {
  const html = renderTexToHtml(tex, true);

  return (
    <div
      className={[
        "math-block",
        !numbered ? "math-block-unnumbered" : "",
        className
      ]
        .filter(Boolean)
        .join(" ")}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

export function MathInline({ className, tex }: MathInlineProps) {
  const html = renderTexToHtml(tex, false);

  return (
    <span
      className={["math-inline", className].filter(Boolean).join(" ")}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
