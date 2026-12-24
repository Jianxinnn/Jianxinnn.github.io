import katex from "katex";

const MATH_SKIP_TAGS = new Set([
  "CODE",
  "NOSCRIPT",
  "OPTION",
  "PRE",
  "SCRIPT",
  "STYLE",
  "TEXTAREA"
]);

/**
 * Fix known MinerU OCR artifacts where LaTeX math symbols appear inside \text{...}.
 */
export function normalizeTex(raw: string): string {
  // Rewrite \text { ... } blocks containing math operators/subscripts (balanced brace aware)
  let result = "";
  let index = 0;

  while (index < raw.length) {
    const match = raw.slice(index).match(/^\\text\s*\{/);
    if (!match) {
      result += raw[index];
      index += 1;
      continue;
    }

    const start = index;
    let cursor = index + match[0].length;
    let depth = 1;

    while (cursor < raw.length && depth > 0) {
      if (raw[cursor] === "\\" && cursor + 1 < raw.length) {
        cursor += 2;
        continue;
      }
      if (raw[cursor] === "{") depth += 1;
      else if (raw[cursor] === "}") depth -= 1;
      cursor += 1;
    }

    if (depth !== 0) {
      result += raw.slice(start);
      break;
    }

    const inner = raw.slice(index + match[0].length, cursor - 1);
    if (/(?:\\leq|\\geq|\\neq|\\cdots|_\{|\^\{)/.test(inner)) {
      const leadMatch = inner.match(/^(\(?for all\s+|if\s+)(.+?)(\)?)$/i);
      if (leadMatch) {
        const [, prefix, expr, suffix] = leadMatch;
        result += `\\text{${prefix}} ${expr}${suffix ? `\\text{${suffix}}` : ""}`;
      } else {
        result += inner;
      }
    } else {
      result += raw.slice(start, cursor);
    }

    index = cursor;
  }

  return result;
}

export function renderTexToHtml(tex: string, displayMode: boolean): string {
  return katex.renderToString(normalizeTex(tex), {
    displayMode,
    strict: false,
    throwOnError: false,
    trust: false
  });
}

type MathSegment =
  | { type: "text"; value: string }
  | { type: "math"; value: string; display: boolean };

function isEscaped(input: string, index: number): boolean {
  let slashes = 0;
  let cursor = index - 1;
  while (cursor >= 0 && input[cursor] === "\\") {
    slashes += 1;
    cursor -= 1;
  }
  return slashes % 2 === 1;
}

/**
 * Split plain text containing $$...$$, \[...\], \(...\), or $...$ into segments.
 */
export function splitMathText(input: string): MathSegment[] {
  const segments: MathSegment[] = [];
  let textStart = 0;
  let index = 0;

  const flushText = (end: number) => {
    if (end > textStart) {
      segments.push({ type: "text", value: input.slice(textStart, end) });
    }
  };

  while (index < input.length) {
    // Display math: $$...$$
    if (input[index] === "$" && input[index + 1] === "$" && !isEscaped(input, index)) {
      let end = index + 2;
      while (end < input.length - 1) {
        if (input[end] === "$" && input[end + 1] === "$" && !isEscaped(input, end)) {
          break;
        }
        end += 1;
      }
      if (end < input.length - 1 && input[end] === "$" && input[end + 1] === "$") {
        const value = input.slice(index + 2, end);
        if (value.trim()) {
          flushText(index);
          segments.push({ type: "math", value, display: true });
          index = end + 2;
          textStart = index;
          continue;
        }
      }
    }

    // Display math: \[...\]
    if (input[index] === "\\" && input[index + 1] === "[" && !isEscaped(input, index)) {
      const end = input.indexOf("\\]", index + 2);
      if (end !== -1) {
        const value = input.slice(index + 2, end);
        if (value.trim()) {
          flushText(index);
          segments.push({ type: "math", value, display: true });
          index = end + 2;
          textStart = index;
          continue;
        }
      }
    }

    // Inline math: \(...\)
    if (input[index] === "\\" && input[index + 1] === "(" && !isEscaped(input, index)) {
      const end = input.indexOf("\\)", index + 2);
      if (end !== -1) {
        const value = input.slice(index + 2, end);
        if (value.trim()) {
          flushText(index);
          segments.push({ type: "math", value, display: false });
          index = end + 2;
          textStart = index;
          continue;
        }
      }
    }

    // Inline math: $...$ (single line, no leading/trailing whitespace next to $)
    if (
      input[index] === "$" &&
      input[index + 1] !== "$" &&
      !isEscaped(input, index) &&
      index + 1 < input.length &&
      !/\s/.test(input[index + 1])
    ) {
      let end = index + 1;
      let found = -1;
      while (end < input.length && input[end] !== "\n") {
        if (
          input[end] === "$" &&
          input[end + 1] !== "$" &&
          !isEscaped(input, end) &&
          !/\s/.test(input[end - 1])
        ) {
          found = end;
          break;
        }
        end += 1;
      }

      if (found !== -1) {
        const value = input.slice(index + 1, found);
        flushText(index);
        segments.push({ type: "math", value, display: false });
        index = found + 1;
        textStart = index;
        continue;
      }
    }

    index += 1;
  }

  flushText(input.length);
  return segments;
}

/**
 * Render LaTeX delimiters inside a DOM subtree using self-hosted KaTeX.
 * Safe to call repeatedly: already-rendered .katex nodes are skipped.
 */
export function renderMathInElement(root: HTMLElement): void {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      const parent = node.parentElement;
      if (!parent) {
        return NodeFilter.FILTER_REJECT;
      }
      if (MATH_SKIP_TAGS.has(parent.tagName) || parent.closest(".katex, pre, code")) {
        return NodeFilter.FILTER_REJECT;
      }
      const value = node.nodeValue ?? "";
      if (!value.includes("$") && !value.includes("\\(") && !value.includes("\\[")) {
        return NodeFilter.FILTER_REJECT;
      }
      return NodeFilter.FILTER_ACCEPT;
    }
  });

  const textNodes: Text[] = [];
  let current = walker.nextNode();
  while (current) {
    textNodes.push(current as Text);
    current = walker.nextNode();
  }

  for (const textNode of textNodes) {
    const raw = textNode.nodeValue ?? "";
    const parts = splitMathText(raw);

    if (!parts.some((part) => part.type === "math")) {
      continue;
    }

    const fragment = document.createDocumentFragment();

    for (const part of parts) {
      if (part.type === "text") {
        fragment.appendChild(document.createTextNode(part.value));
      } else {
        const container = document.createElement(part.display ? "div" : "span");
        container.className = part.display ? "katex-display-wrap" : "katex-inline-wrap";
        container.innerHTML = renderTexToHtml(part.value, part.display);
        fragment.appendChild(container);
      }
    }

    textNode.parentNode?.replaceChild(fragment, textNode);
  }
}
