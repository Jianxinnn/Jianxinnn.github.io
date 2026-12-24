import type { MDXComponents } from "mdx/types";
import type { ComponentPropsWithoutRef } from "react";

export function useMDXComponents(components: MDXComponents): MDXComponents {
  return {
    table: ({ children, ...props }: ComponentPropsWithoutRef<"table">) => (
      <div className="table-scroll-wrap">
        <table {...props}>{children}</table>
      </div>
    ),
    ...components
  };
}
