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
      kindLabel?: string
      title?: string
      titleNodes?: InlineNode[]
      children: BlockNode[]
    }

export interface ParsedLatexDocument {
  title?: string
  titleNodes?: InlineNode[]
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
  'exercise',
  'problem',
  'solution',
  'conjecture',
  'fact',
  'observation',
  'notation',
  'assumption',
  'summary',
  'warning',
  'abstract',
])

const CONTAINER_ENVIRONMENTS = new Set([
  'center',
  'flushleft',
  'flushright',
  'quote',
  'quotation',
  'minipage',
])

const DISPLAY_MATH_ENVIRONMENTS = new Map<string, 'unwrap' | 'aligned' | 'gathered'>([
  ['equation', 'unwrap'],
  ['equation*', 'unwrap'],
  ['displaymath', 'unwrap'],
  ['align', 'aligned'],
  ['align*', 'aligned'],
  ['flalign', 'aligned'],
  ['flalign*', 'aligned'],
  ['eqnarray', 'aligned'],
  ['eqnarray*', 'aligned'],
  ['gather', 'gathered'],
  ['gather*', 'gathered'],
  ['multline', 'gathered'],
  ['multline*', 'gathered'],
])

function isEscaped(source: string, index: number): boolean {
  let slashCount = 0
  for (let i = index - 1; i >= 0 && source[i] === '\\'; i -= 1) {
    slashCount += 1
  }
  return slashCount % 2 === 1
}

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
        if (line[i] === '%' && !isEscaped(line, i)) {
          return line.slice(0, i)
        }
      }
      return line
    })
    .join('\n')
}

function stripCommandWithArg(source: string, commandName: string): string {
  const pattern = new RegExp(`\\\\${commandName}(?![a-zA-Z])`, 'g')
  let result = ''
  let lastIndex = 0
  let match: RegExpExecArray | null

  while ((match = pattern.exec(source)) !== null) {
    const arg = readBracedArg(source, match.index + match[0].length)
    if (!arg) continue
    result += source.slice(lastIndex, match.index)
    lastIndex = arg.nextIndex
    pattern.lastIndex = arg.nextIndex
  }
  result += source.slice(lastIndex)
  return result
}

function extractCustomTheoremLabels(preamble: string): Map<string, string> {
  const map = new Map<string, string>()
  const pattern = /\\newtheorem\*?\s*\{([a-zA-Z*]+)\}/g
  let match: RegExpExecArray | null

  while ((match = pattern.exec(preamble)) !== null) {
    const envName = match[1].toLowerCase()
    let cursor = match.index + match[0].length
    const maybeSibling = readBracketArg(preamble, cursor)
    if (maybeSibling) cursor = maybeSibling.nextIndex
    const labelArg = readBracedArg(preamble, cursor)
    if (labelArg) {
      const cleanLabel = normalizePlainSegment(labelArg.value.trim())
      if (cleanLabel) {
        map.set(envName, cleanLabel)
      }
    }
  }
  return map
}

function extractTitleFromPreamble(source: string): string | undefined {
  const match = source.match(/\\title(?![a-zA-Z])/)
  if (!match || match.index === undefined) return undefined
  const arg = readBracedArg(source, match.index + match[0].length)
  return arg?.value.trim() || undefined
}

function extractBodyAndMetadata(rawSource: string): {
  title?: string
  body: string
  customCallouts: Map<string, string>
} {
  const cleaned = stripLatexComments(rawSource)
  const beginDoc = cleaned.indexOf('\\begin{document}')
  const preamble = beginDoc >= 0 ? cleaned.slice(0, beginDoc) : cleaned
  const title = extractTitleFromPreamble(preamble) ?? extractTitleFromPreamble(cleaned)
  const customCallouts = extractCustomTheoremLabels(preamble)

  let body: string
  if (beginDoc >= 0) {
    body = cleaned.slice(beginDoc + '\\begin{document}'.length)
    const endDoc = body.indexOf('\\end{document}')
    if (endDoc >= 0) {
      body = body.slice(0, endDoc)
    }
  } else if (/\\(?:documentclass|usepackage|newtheorem)(?![a-zA-Z])/.test(cleaned)) {
    // Preamble-only input while user/LLM is still authoring \begin{document}.
    body = ''
  } else {
    body = cleaned
  }

  body = stripCommandWithArg(body, 'label')
  body = stripCommandWithArg(body, 'thispagestyle')
  body = stripCommandWithArg(body, 'pagestyle')
  body = body
    .replace(/\\(?:maketitle|tableofcontents|newpage|clearpage|pagebreak|noindent)\b/g, '')
    .trim()

  return { title, body, customCallouts }
}

function normalizePlainSegment(text: string): string {
  return text
    .replace(/\\textbackslash(?![a-zA-Z])\s*/g, '\\')
    .replace(/\\(?:ldots|dots)(?![a-zA-Z])\s*/g, '…')
    .replace(/\\qquad(?![a-zA-Z])\s*/g, '    ')
    .replace(/\\quad(?![a-zA-Z])\s*/g, '  ')
    .replace(/\\&/g, '&')
    .replace(/\\%/g, '%')
    .replace(/\\\$/g, '$')
    .replace(/\\_/g, '_')
    .replace(/\\#/g, '#')
    .replace(/\\\{/g, '{')
    .replace(/\\\}/g, '}')
    .replace(/\\ /g, ' ')
    .replace(/---/g, '—')
    .replace(/--/g, '–')
    .replace(/``/g, '“')
    .replace(/''/g, '”')
    .replace(/~/g, ' ')
}

function findUnescapedDollar(source: string, fromIndex: number): number {
  for (let i = fromIndex; i < source.length; i += 1) {
    if (source[i] === '$' && !isEscaped(source, i)) {
      return i
    }
  }
  return -1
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
    if (source.startsWith('\\(', i) && !isEscaped(source, i)) {
      const end = source.indexOf('\\)', i + 2)
      if (end !== -1) {
        flushBuffer()
        nodes.push({ type: 'math', tex: source.slice(i + 2, end).trim() })
        i = end + 2
        continue
      }
    }

    // Inline fallback for $$ ... $$ if encountered inside inline context (e.g. list item)
    if (source.startsWith('$$', i) && !isEscaped(source, i)) {
      let end = i + 2
      while (end < source.length) {
        if (source.startsWith('$$', end) && !isEscaped(source, end)) break
        end += 1
      }
      if (end < source.length) {
        flushBuffer()
        nodes.push({ type: 'math', tex: cleanMathTex(source.slice(i + 2, end)) })
        i = end + 2
        continue
      }
    }

    // Inline math $ ... $ (single $)
    if (source[i] === '$' && !isEscaped(source, i) && source[i + 1] !== '$') {
      const end = findUnescapedDollar(source, i + 1)
      if (end !== -1) {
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

    const plainWrapMatch = source.slice(i).match(/^\\(underline|textrm|textsf|textsc|text)(?![a-zA-Z])/)
    if (plainWrapMatch) {
      const arg = readBracedArg(source, i + plainWrapMatch[0].length)
      if (arg) {
        flushBuffer()
        nodes.push(...parseInlineLatex(arg.value))
        i = arg.nextIndex
        continue
      }
    }

    const codeMatch = source.slice(i).match(/^\\(texttt|url)(?![a-zA-Z])/)
    if (codeMatch) {
      const arg = readBracedArg(source, i + codeMatch[0].length)
      if (arg) {
        flushBuffer()
        nodes.push({ type: 'code', text: normalizePlainSegment(arg.value) })
        i = arg.nextIndex
        continue
      }
    }

    const hrefMatch = source.slice(i).match(/^\\href(?![a-zA-Z])/)
    if (hrefMatch) {
      const urlArg = readBracedArg(source, i + hrefMatch[0].length)
      const labelArg = urlArg ? readBracedArg(source, urlArg.nextIndex) : null
      if (urlArg && labelArg) {
        flushBuffer()
        nodes.push(...parseInlineLatex(labelArg.value))
        i = labelArg.nextIndex
        continue
      }
    }

    const refMatch = source.slice(i).match(/^\\(eqref|ref|pageref|cite)(?![a-zA-Z])/)
    if (refMatch) {
      const arg = readBracedArg(source, i + refMatch[0].length)
      if (arg) {
        flushBuffer()
        const label = arg.value.trim()
        nodes.push({
          type: 'code',
          text: refMatch[1] === 'eqref' ? `(${label})` : `[${label}]`,
        })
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

function cleanMathTex(tex: string): string {
  return stripCommandWithArg(tex, 'label')
    .replace(/\\(?:nonumber|notag)(?![a-zA-Z])/g, '')
    .trim()
}

function findMatchingEnvEnd(source: string, envName: string, searchFrom: number): number {
  const escapedName = envName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const tagRegex = new RegExp(`\\\\(begin|end)\\{${escapedName}\\}`, 'g')
  tagRegex.lastIndex = searchFrom

  let depth = 1
  let match: RegExpExecArray | null
  while ((match = tagRegex.exec(source)) !== null) {
    if (match[1] === 'begin') {
      depth += 1
    } else {
      depth -= 1
      if (depth === 0) {
        return match.index
      }
    }
  }
  return -1
}

function splitTopLevelListItems(body: string): string[] {
  const items: string[] = []
  let depth = 0
  let currentStart = -1
  let i = 0

  while (i < body.length) {
    if (body.startsWith('\\begin{itemize}', i) || body.startsWith('\\begin{enumerate}', i)) {
      depth += 1
      i += body[i + 7] === 'i' ? '\\begin{itemize}'.length : '\\begin{enumerate}'.length
      continue
    }
    if (body.startsWith('\\end{itemize}', i) || body.startsWith('\\end{enumerate}', i)) {
      depth = Math.max(0, depth - 1)
      i += body[i + 5] === 'i' ? '\\end{itemize}'.length : '\\end{enumerate}'.length
      continue
    }
    if (depth === 0 && body.startsWith('\\item', i) && !/[a-zA-Z]/.test(body[i + 5] ?? '')) {
      if (currentStart !== -1) {
        items.push(body.slice(currentStart, i))
      }
      currentStart = i + 5
      i += 5
      continue
    }
    i += 1
  }

  if (currentStart !== -1) {
    items.push(body.slice(currentStart))
  }
  return items
}

function parseListItems(body: string): InlineNode[][] {
  return splitTopLevelListItems(body)
    .map((item) => item.trim())
    .filter(Boolean)
    .map((item) => {
      const opt = readBracketArg(item, 0)
      if (opt) {
        const rest = item.slice(opt.nextIndex).trim()
        const labelNodes: InlineNode[] = [
          { type: 'bold', children: parseInlineLatex(opt.value.trim()) },
          { type: 'text', text: ' ' },
        ]
        return [...labelNodes, ...parseInlineLatex(rest.replace(/\s+/g, ' '))]
      }
      return parseInlineLatex(item.replace(/\s+/g, ' '))
    })
}

function transformMathEnvironment(envName: string, inner: string): string {
  const mode = DISPLAY_MATH_ENVIRONMENTS.get(envName)
  const cleaned = cleanMathTex(inner)
  if (mode === 'aligned') {
    return `\\begin{aligned}\n${cleaned}\n\\end{aligned}`
  }
  if (mode === 'gathered') {
    return `\\begin{gathered}\n${cleaned}\n\\end{gathered}`
  }
  return cleaned
}

function parseBlocks(source: string, customCallouts: Map<string, string>): BlockNode[] {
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

    // Headings: \section, \subsection, \subsubsection, \paragraph (with optional * and [short])
    const headingMatch = rest.match(/^\\(?:(sub)*section|paragraph)\*?(?=\s*[\[{])/)
    if (headingMatch) {
      const cmd = headingMatch[0]
      let argCursor = cursor + cmd.length
      const shortArg = readBracketArg(source, argCursor)
      if (shortArg) argCursor = shortArg.nextIndex
      const arg = readBracedArg(source, argCursor)
      if (arg) {
        flushParagraph()
        const level: 1 | 2 | 3 =
          cmd.startsWith('\\subsubsection') || cmd.startsWith('\\paragraph')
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
    if (rest.startsWith('\\[') && !isEscaped(source, cursor)) {
      const closeIndex = source.indexOf('\\]', cursor + 2)
      if (closeIndex !== -1) {
        flushParagraph()
        blocks.push({ type: 'displayMath', tex: cleanMathTex(source.slice(cursor + 2, closeIndex)) })
        cursor = closeIndex + 2
        continue
      }
    }

    // Display math $$ ... $$
    if (rest.startsWith('$$') && !isEscaped(source, cursor)) {
      let closeIndex = cursor + 2
      while (closeIndex < source.length) {
        if (source.startsWith('$$', closeIndex) && !isEscaped(source, closeIndex)) break
        closeIndex += 1
      }
      if (closeIndex < source.length) {
        flushParagraph()
        blocks.push({ type: 'displayMath', tex: cleanMathTex(source.slice(cursor + 2, closeIndex)) })
        cursor = closeIndex + 2
        continue
      }
    }

    // Environments \begin{env} ... \end{env}
    const envMatch = rest.match(/^\\begin\{([a-zA-Z*]+)\}/)
    if (envMatch) {
      const envName = envMatch[1]
      const normalizedEnv = envName.toLowerCase()
      const endTag = `\\end{${envName}}`
      const searchStart = cursor + envMatch[0].length
      const endIndex = findMatchingEnvEnd(source, envName, searchStart)

      if (endIndex !== -1) {
        let innerStart = searchStart
        const nextCursor = endIndex + endTag.length

        if (DISPLAY_MATH_ENVIRONMENTS.has(normalizedEnv)) {
          flushParagraph()
          blocks.push({
            type: 'displayMath',
            tex: transformMathEnvironment(normalizedEnv, source.slice(innerStart, endIndex)),
          })
          cursor = nextCursor
          continue
        }

        if (normalizedEnv === 'itemize' || normalizedEnv === 'enumerate') {
          flushParagraph()
          blocks.push({
            type: 'list',
            ordered: normalizedEnv === 'enumerate',
            items: parseListItems(source.slice(innerStart, endIndex)),
          })
          cursor = nextCursor
          continue
        }

        const customLabel = customCallouts.get(normalizedEnv)
        if (CALLOUT_ENVIRONMENTS.has(normalizedEnv) || customLabel !== undefined) {
          flushParagraph()
          let title: string | undefined
          const optionalTitle = readBracketArg(source, innerStart)
          if (optionalTitle) {
            title = optionalTitle.value.trim()
            innerStart = optionalTitle.nextIndex
          }
          const inner = source.slice(innerStart, endIndex).trim()
          blocks.push({
            type: 'callout',
            kind: normalizedEnv,
            kindLabel: customLabel,
            title,
            titleNodes: title ? parseInlineLatex(title) : undefined,
            children: parseBlocks(inner, customCallouts),
          })
          cursor = nextCursor
          continue
        }

        if (CONTAINER_ENVIRONMENTS.has(normalizedEnv)) {
          flushParagraph()
          if (normalizedEnv === 'minipage') {
            const posArg = readBracketArg(source, innerStart)
            if (posArg) innerStart = posArg.nextIndex
            const widthArg = readBracedArg(source, innerStart)
            if (widthArg) innerStart = widthArg.nextIndex
          }
          const inner = source.slice(innerStart, endIndex).trim()
          blocks.push(...parseBlocks(inner, customCallouts))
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
  const { title, body, customCallouts } = extractBodyAndMetadata(rawSource)
  return {
    title: title ? normalizePlainSegment(title) : undefined,
    titleNodes: title ? parseInlineLatex(title) : undefined,
    blocks: parseBlocks(body, customCallouts),
  }
}
