import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import {
  BilingualArticleContent,
  type BilingualSegment
} from "@/components/bilingual-article-content";
import {
  formatDate,
  getDateYear,
  groupEntriesByMonth,
  monthLabel
} from "@/lib/content";
import { renderTexToHtml, splitMathText } from "@/lib/math";

describe("BilingualArticleContent", () => {
  it("keeps figure captions and text segments immediately following image-only segments", () => {
    const segments: BilingualSegment[] = [
      { kind: "html", zh: "<p>前文段落</p>", en: "<p>Intro paragraph</p>" },
      { kind: "html", zh: '<p><img src="/a.jpg" /></p>', en: '<p><img src="/a.jpg" /></p>' },
      { kind: "html", zh: '<p><img src="/b.jpg" /></p>', en: '<p><img src="/b.jpg" /></p>' },
      { kind: "html", zh: "<p>图 1：重要图注</p>", en: "<p>Figure 1: Crucial caption</p>" },
      { kind: "html", zh: "<p>后续正文</p>", en: "<p>Following body text</p>" }
    ];

    const zhHtml = renderToStaticMarkup(
      createElement(BilingualArticleContent, { mode: "zh", segments })
    );
    const bothHtml = renderToStaticMarkup(
      createElement(BilingualArticleContent, { mode: "both", segments })
    );

    expect(zhHtml).toContain("前文段落");
    expect(zhHtml).toContain("/a.jpg");
    expect(zhHtml).toContain("/b.jpg");
    expect(zhHtml).toContain("图 1：重要图注");
    expect(zhHtml).toContain("后续正文");
    expect(zhHtml).toContain("is-count-2");

    expect(bothHtml).toContain("图 1：重要图注");
    expect(bothHtml).toContain("Figure 1: Crucial caption");
  });
});

describe("lib/content UTC date helpers", () => {
  it("formats date-only strings deterministically in UTC", () => {
    expect(formatDate("2026-01-01")).toBe("Jan 1, 2026");
    expect(getDateYear("2026-01-01")).toBe("2026");
    expect(monthLabel("2026-08-01")).toBe("AUGUST 2026");
  });

  it("groups entries monotonically by publication month even if older entry was updated", () => {
    const groups = groupEntriesByMonth([
      {
        slug: "old-updated",
        title: "Old Updated",
        summary: "Summary",
        date: "2026-05-10",
        updated: "2026-08-20",
        type: "note"
      },
      {
        slug: "newer-post",
        title: "Newer Post",
        summary: "Summary",
        date: "2026-08-05",
        type: "writing"
      }
    ]);

    expect(groups.map((group) => group.label)).toEqual(["AUGUST 2026", "MAY 2026"]);
  });
});

describe("lib/math KaTeX renderer", () => {
  it("splits display and inline math without corrupting normal text or currency", () => {
    const parts = splitMathText("Cost is $ 100 and $x_t + y_t$ plus $$E = mc^2$$.");
    const mathParts = parts.filter((part) => part.type === "math");

    expect(mathParts).toHaveLength(2);
    expect(mathParts[0]).toEqual({ type: "math", value: "x_t + y_t", display: false });
    expect(mathParts[1]).toEqual({ type: "math", value: "E = mc^2", display: true });
  });

  it("renders normalized MinerU OCR edge-case equations without KaTeX errors", () => {
    const html = renderTexToHtml(
      String.raw`\begin{array}{l} 0 & \text {if x_{j} = z_{j}} \end{array}`,
      true
    );

    expect(html).toContain("katex-display");
    expect(html).not.toContain("katex-error");
  });
});
