export type InlineNode =
  | { type: 'text'; text: string }
  | { type: 'bold'; children: InlineNode[] }
  | { type: 'italic'; children: InlineNode[] }
  | { type: 'code'; text: string }
  | { type: 'math'; tex: string }
  | { type: 'linebreak' }

export type BlockNode =
  | { type: 'heading'; level: 1 | 2 | 3; children: InlineNode[] }
  | { type: 'paragraph'; children: InlineNode[] }
  | { type: 'displayMath'; tex: string }
  | { type: 'list'; ordered: boolean; items: InlineNode[][] }
  | {
      type: 'callout'
      kind: string
      title?: string
      children: BlockNode[]
    }

export interface ParsedLatexDocument {
  title?: string
  blocks: BlockNode[]
}

const CALLOUT_ENVIRONMENTS = new Set([
  'theorem',
  'lemma',
  'proposition',
  'corollary',
  'definition',
  'remark',
  'example',
  'proof',
  'note',
  'claim',
  'axiom',
])

const DISPLAY_MATH_ENVIRONMENTS = new Map<string, 'unwrap' | 'aligned' | 'gathered'>([
  ['equation', 'unwrap'],
  ['equation*', 'unwrap'],
  ['displaymath', 'unwrap'],
  ['align', 'aligned'],
  ['align*', 'aligned'],
  ['gather', 'gathered'],
  ['gather*', 'gathered'],
  ['multline', 'gathered'],
  ['multline*', 'gathered'],
])

function readBracedArg(source: string, startIndex: number): { value: string; nextIndex: number } | null {
  let cursor = startIndex
  while (cursor < source.length && /\s/.test(source[cursor])) cursor += 1
  if (source[cursor] !== '{') return null

  let depth = 0
  const contentStart = cursor + 1
  for (let i = cursor; i < source.length; i += 1) {
    const ch = source[i]
    if (ch === '\\' && i + 1 < source.length) {
      i += 1
      continue
    }
    if (ch === '{') depth += 1
    else if (ch === '}') {
      depth -= 1
      if (depth === 0) {
        return { value: source.slice(contentStart, i), nextIndex: i + 1 }
      }
    }
  }
  return null
}

function readBracketArg(source: string, startIndex: number): { value: string; nextIndex: number } | null {
  let cursor = startIndex
  while (cursor < source.length && /\s/.test(source[cursor])) cursor += 1
  if (source[cursor] !== '[') return null

  let depth = 0
  const contentStart = cursor + 1
  for (let i = cursor; i < source.length; i += 1) {
    const ch = source[i]
    if (ch === '\\' && i + 1 < source.length) {
      i += 1
      continue
    }
    if (ch === '[') depth += 1
    else if (ch === ']') {
      depth -= 1
      if (depth === 0) {
        return { value: source.slice(contentStart, i), nextIndex: i + 1 }
      }
    }
  }
  return null
}

function stripLatexComments(source: string): string {
  return source
    .split(/\r?\n/)
    .map((line) => {
      for (let i = 0; i < line.length; i += 1) {
        if (line[i] === '%' && (i === 0 || line[i - 1] !== '\\')) {
          return line.slice(0, i)
        }
      }
      return line
    })
    .join('\n')
}

function extractBodyAndTitle(rawSource: string): { title?: string; body: string } {
  const cleaned = stripLatexComments(rawSource)
  const titleMatch = cleaned.match(/\\title\s*\{([^}]*)\}/)
  const title = titleMatch?.[1]?.trim() || undefined

  const beginDoc = cleaned.indexOf('\\begin{document}')
  let body = beginDoc >= 0 ? cleaned.slice(beginDoc + '\\begin{document}'.length) : cleaned
  const endDoc = body.indexOf('\\end{document}')
  if (endDoc >= 0) {
    body = body.slice(0, endDoc)
  }

  body = body.replace(/\\maketitle\b/g, '').trim()
  return { title, body }
}

function normalizePlainSegment(text: string): string {
  return text
    .replace(/\\&/g, '&')
    .replace(/\\%/g, '%')
    .replace(/\\\$/g, '$')
    .replace(/\\_/g, '_')
    .replace(/\\\{/g, '{')
    .replace(/\\\}/g, '}')
    .replace(/---/g, '—')
    .replace(/--/g, '–')
    .replace(/``/g, '“')
    .replace(/''/g, '”')
    .replace(/~/g, ' ')
}

export function parseInlineLatex(source: string): InlineNode[] {
  const nodes: InlineNode[] = []
  let buffer = ''
  let i = 0

  const flushBuffer = () => {
    if (!buffer) return
    const normalized = normalizePlainSegment(buffer)
    if (normalized) {
      nodes.push({ type: 'text', text: normalized })
    }
    buffer = ''
  }

  while (i < source.length) {
    // Inline math \( ... \)
    if (source.startsWith('\\(', i)) {
      const end = source.indexOf('\\)', i + 2)
      if (end !== -1) {
        flushBuffer()
        nodes.push({ type: 'math', tex: source.slice(i + 2, end).trim() })
        i = end + 2
        continue
      }
    }

    // Inline math $ ... $ (single $)
    if (source[i] === '$' && (i === 0 || source[i - 1] !== '\\') && source[i + 1] !== '$') {
      let end = i + 1
      while (end < source.length) {
        if (source[end] === '$' && source[end - 1] !== '\\') break
        end += 1
      }
      if (end < source.length) {
        flushBuffer()
        nodes.push({ type: 'math', tex: source.slice(i + 1, end).trim() })
        i = end + 1
        continue
      }
    }

    // Explicit line breaks \\ or \newline
    if (source.startsWith('\\\\', i)) {
      flushBuffer()
      nodes.push({ type: 'linebreak' })
      i += 2
      continue
    }
    if (source.startsWith('\\newline', i) && !/[a-zA-Z]/.test(source[i + 8] ?? '')) {
      flushBuffer()
      nodes.push({ type: 'linebreak' })
      i += 8
      continue
    }

    // Formatting commands
    const boldMatch = source.slice(i).match(/^\\textbf(?![a-zA-Z])/)
    if (boldMatch) {
      const arg = readBracedArg(source, i + boldMatch[0].length)
      if (arg) {
        flushBuffer()
        nodes.push({ type: 'bold', children: parseInlineLatex(arg.value) })
        i = arg.nextIndex
        continue
      }
    }

    const italicMatch = source.slice(i).match(/^\\(textit|emph)(?![a-zA-Z])/)
    if (italicMatch) {
      const arg = readBracedArg(source, i + italicMatch[0].length)
      if (arg) {
        flushBuffer()
        nodes.push({ type: 'italic', children: parseInlineLatex(arg.value) })
        i = arg.nextIndex
        continue
      }
    }

    const codeMatch = source.slice(i).match(/^\\texttt(?![a-zA-Z])/)
    if (codeMatch) {
      const arg = readBracedArg(source, i + codeMatch[0].length)
      if (arg) {
        flushBuffer()
        nodes.push({ type: 'code', text: normalizePlainSegment(arg.value) })
        i = arg.nextIndex
        continue
      }
    }

    buffer += source[i]
    i += 1
  }

  flushBuffer()
  return nodes
}

function parseListItems(body: string): InlineNode[][] {
  const parts = body.split(/\\item\b/)
  return parts
    .slice(1)
    .map((item) => item.trim())
    .filter(Boolean)
    .map((item) => parseInlineLatex(item.replace(/\s+/g, ' ')))
}

function transformMathEnvironment(envName: string, inner: string): string {
  const mode = DISPLAY_MATH_ENVIRONMENTS.get(envName)
  const trimmed = inner.trim()
  if (mode === 'aligned') {
    return `\\begin{aligned}\n${trimmed}\n\\end{aligned}`
  }
  if (mode === 'gathered') {
    return `\\begin{gathered}\n${trimmed}\n\\end{gathered}`
  }
  return trimmed
}

function parseBlocks(source: string): BlockNode[] {
  const blocks: BlockNode[] = []
  let cursor = 0
  let paragraphBuffer = ''

  const flushParagraph = () => {
    const trimmed = paragraphBuffer.trim()
    paragraphBuffer = ''
    if (!trimmed) return
    const chunks = trimmed.split(/\n\s*\n+/)
    for (const chunk of chunks) {
      const compact = chunk.replace(/\s*\n\s*/g, ' ').trim()
      if (!compact) continue
      blocks.push({ type: 'paragraph', children: parseInlineLatex(compact) })
    }
  }

  while (cursor < source.length) {
    const rest = source.slice(cursor)

    // Headings: \section, \subsection, \subsubsection (with optional *)
    const headingMatch = rest.match(/^\\(sub)*section\*?(?=\s*\{)/)
    if (headingMatch) {
      const cmd = headingMatch[0]
      const arg = readBracedArg(source, cursor + cmd.length)
      if (arg) {
        flushParagraph()
        const level: 1 | 2 | 3 = cmd.startsWith('\\subsubsection')
          ? 3
          : cmd.startsWith('\\subsection')
            ? 2
            : 1
        blocks.push({ type: 'heading', level, children: parseInlineLatex(arg.value.trim()) })
        cursor = arg.nextIndex
        continue
      }
    }

    // Display math \[ ... \]
    if (rest.startsWith('\\[')) {
      const closeIndex = source.indexOf('\\]', cursor + 2)
      if (closeIndex !== -1) {
        flushParagraph()
        blocks.push({ type: 'displayMath', tex: source.slice(cursor + 2, closeIndex).trim() })
        cursor = closeIndex + 2
        continue
      }
    }

    // Display math $$ ... $$
    if (rest.startsWith('$$')) {
      const closeIndex = source.indexOf('$$', cursor + 2)
      if (closeIndex !== -1) {
        flushParagraph()
        blocks.push({ type: 'displayMath', tex: source.slice(cursor + 2, closeIndex).trim() })
        cursor = closeIndex + 2
        continue
      }
    }

    // Environments \begin{env} ... \end{env}
    const envMatch = rest.match(/^\\begin\{([a-zA-Z*]+)\}/)
    if (envMatch) {
      const envName = envMatch[1]
      const endTag = `\\end{${envName}}`
      const endIndex = source.indexOf(endTag, cursor + envMatch[0].length)
      if (endIndex !== -1) {
        let innerStart = cursor + envMatch[0].length
        let title: string | undefined
        if (CALLOUT_ENVIRONMENTS.has(envName.toLowerCase())) {
          const optionalTitle = readBracketArg(source, innerStart)
          if (optionalTitle) {
            title = optionalTitle.value.trim()
            innerStart = optionalTitle.nextIndex
          }
        }
        const inner = source.slice(innerStart, endIndex)
        const nextCursor = endIndex + endTag.length

        if (DISPLAY_MATH_ENVIRONMENTS.has(envName)) {
          flushParagraph()
          blocks.push({
            type: 'displayMath',
            tex: transformMathEnvironment(envName, inner),
          })
          cursor = nextCursor
          continue
        }

        if (envName === 'itemize' || envName === 'enumerate') {
          flushParagraph()
          blocks.push({
            type: 'list',
            ordered: envName === 'enumerate',
            items: parseListItems(inner),
          })
          cursor = nextCursor
          continue
        }

        if (CALLOUT_ENVIRONMENTS.has(envName.toLowerCase())) {
          flushParagraph()
          blocks.push({
            type: 'callout',
            kind: envName.toLowerCase(),
            title,
            children: parseBlocks(inner.trim()),
          })
          cursor = nextCursor
          continue
        }
      }
    }

    paragraphBuffer += source[cursor]
    cursor += 1
  }

  flushParagraph()
  return blocks
}

export function parseLatexDocument(rawSource: string): ParsedLatexDocument {
  if (!rawSource.trim()) {
    return { blocks: [] }
  }
  const { title, body } = extractBodyAndTitle(rawSource)
  return {
    title,
    blocks: parseBlocks(body),
  }
}
