import { useState, useEffect, useRef, useMemo } from 'react'
import ReactMarkdown from 'react-markdown'

// Seeded random for consistent scrambling
function seededRandom(seed) {
  const x = Math.sin(seed) * 10000
  return x - Math.floor(x)
}

// Scramble a word (keep first and last letter, shuffle middle)
function scrambleWord(word, seed) {
  if (word.length <= 3) return word
  const first = word[0]
  const last = word[word.length - 1]
  const middle = word.slice(1, -1).split('')
  // Seeded shuffle
  for (let i = middle.length - 1; i > 0; i--) {
    const j = Math.floor(seededRandom(seed + i) * (i + 1))
    ;[middle[i], middle[j]] = [middle[j], middle[i]]
  }
  return first + middle.join('') + last
}

// Scramble 100% of words in text (deterministic based on text content)
function scrambleText(text) {
  let seed = 0
  for (let i = 0; i < text.length; i++) seed += text.charCodeAt(i)

  return text.split(/(\s+)/).map((word, i) => {
    // Keep whitespace as-is
    if (/^\s+$/.test(word)) return word
    // Scramble all words
    return scrambleWord(word, seed + i)
  }).join('')
}

// Format tool calls into human-readable text
function formatToolCall(name, args) {
  switch (name) {
    case 'filter_memos': {
      const parts = []
      if (args.speaker) parts.push(args.speaker)
      if (args.month) parts.push(args.month)
      if (args.topic) parts.push(args.topic)
      if (args.emotion) parts.push(args.emotion)
      if (args.min_importance) parts.push(`importance >= ${args.min_importance}`)
      if (args.person_mentioned) parts.push(`mentions ${args.person_mentioned}`)
      return `Filtering by ${parts.join(', ') || 'all'}`
    }
    case 'semantic_search': {
      const query = args.query?.length > 50 ? args.query.slice(0, 50) + '...' : args.query
      const topK = args.top_k && args.top_k !== 10 ? ` (top ${args.top_k})` : ''
      return `Searching: "${query}"${topK}`
    }
    case 'get_memos_by_ids': {
      const count = args.memo_ids?.length || 0
      return `Fetching ${count} memos`
    }
    case 'get_memo_with_context': {
      const window = args.window ? ` (window: ${args.window})` : ''
      return `Getting context for ${args.memo_id}${window}`
    }
    case 'get_summary': {
      if (args.level === 'overall') {
        return `Getting ${args.speaker}'s overall summary`
      }
      return `Getting ${args.speaker}'s ${args.key} summary`
    }
    case 'list_available_summaries':
      return 'Checking available summaries'
    case 'get_memo_stats':
      return 'Getting memo stats'
    case 'generate_as_austin': {
      return `Generating as Austin: "${args.message}"`
    }
    default:
      return name
  }
}

// Format tool results into human-readable text
function formatToolResult(name, result) {
  if (result?.error) {
    return `Error: ${result.message || result.error}`
  }

  switch (name) {
    case 'filter_memos':
    case 'semantic_search': {
      const count = result?.count || 0
      const tokens = result?.estimated_tokens || 0
      if (count === 0) return 'Found 0 memos'
      return `Found ${count} memos (~${tokens.toLocaleString()} tokens)`
    }
    case 'get_memos_by_ids': {
      const count = Array.isArray(result) ? result.length : result?.items?.length || 0
      return `Loaded ${count} memos`
    }
    case 'get_memo_with_context': {
      const count = Array.isArray(result) ? result.length : 0
      return `Loaded ${count} memos`
    }
    case 'get_summary':
      return 'Got summary'
    case 'list_available_summaries':
      return 'Got summary list'
    case 'get_memo_stats':
      return 'Got stats'
    case 'generate_as_austin': {
      if (result?.error) return `Error: ${result.error}`
      const text = result?.text || ''
      return `"${text}"`
    }
    default:
      return 'Done'
  }
}

function App() {
  const [messages, setMessages] = useState([])
  const [apiRounds, setApiRounds] = useState([]) // Array of rounds, each with tool calls
  const [input, setInput] = useState('')
  const [isConnected, setIsConnected] = useState(false)
  const [isLoading, setIsLoading] = useState(false)
  const [scrambleMode, setScrambleMode] = useState(false)
  const wsRef = useRef(null)
  const chatEndRef = useRef(null)
  const toolEndRef = useRef(null)

  useEffect(() => {
    const ws = new WebSocket('ws://localhost:8000/ws/chat')
    wsRef.current = ws

    ws.onopen = () => setIsConnected(true)
    ws.onclose = () => setIsConnected(false)
    ws.onerror = () => setIsConnected(false)

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data)

      switch (data.type) {
        case 'api_call_start':
          // Start a new round
          setApiRounds(prev => [...prev, { loading: true, tools: [] }])
          break
        case 'tool_call':
          // Add tool call to current round
          setApiRounds(prev => {
            if (prev.length === 0) return prev
            const updated = [...prev]
            const currentRound = { ...updated[updated.length - 1] }
            currentRound.tools = [...currentRound.tools, {
              name: data.name,
              args: data.args,
              result: null,
              duration: null
            }]
            updated[updated.length - 1] = currentRound
            return updated
          })
          break
        case 'tool_result':
          // Update the matching tool call with result
          setApiRounds(prev => {
            if (prev.length === 0) return prev
            const updated = [...prev]
            const currentRound = { ...updated[updated.length - 1] }
            currentRound.tools = currentRound.tools.map(tool =>
              tool.name === data.name && tool.result === null
                ? { ...tool, result: data.result, duration: data.duration_ms }
                : tool
            )
            // Mark round as not loading if all tools have results
            const allDone = currentRound.tools.every(t => t.result !== null)
            if (allDone) currentRound.loading = false
            updated[updated.length - 1] = currentRound
            return updated
          })
          break
        case 'token':
          setMessages(prev => {
            const last = prev[prev.length - 1]
            if (last && last.role === 'assistant' && last.streaming) {
              return [...prev.slice(0, -1), { ...last, content: last.content + data.content }]
            }
            return [...prev, { role: 'assistant', content: data.content, streaming: true }]
          })
          break
        case 'done':
          setMessages(prev => {
            const last = prev[prev.length - 1]
            if (last && last.role === 'assistant') {
              return [...prev.slice(0, -1), { ...last, streaming: false }]
            }
            return prev
          })
          // Mark all rounds as complete
          setApiRounds(prev => prev.map(round => ({ ...round, loading: false })))
          setIsLoading(false)
          break
        case 'error':
          setMessages(prev => [...prev, { role: 'error', content: data.message }])
          setIsLoading(false)
          break
      }
    }

    return () => ws.close()
  }, [])

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  useEffect(() => {
    toolEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [apiRounds])

  const sendMessage = () => {
    if (!input.trim() || !wsRef.current || isLoading) return

    setMessages(prev => [...prev, { role: 'user', content: input }])
    setApiRounds([])
    setIsLoading(true)

    wsRef.current.send(JSON.stringify({ type: 'message', content: input }))
    setInput('')
  }

  return (
    <div className="flex h-screen bg-gray-950 text-gray-100">
      {/* Chat Panel - Left */}
      <div className="w-1/2 flex flex-col border-r border-gray-800">
        <div className="p-4 border-b border-gray-800 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <h1 className="text-lg font-semibold">Voice Memo Bot</h1>
            <span className={`w-2 h-2 rounded-full ${isConnected ? 'bg-green-500' : 'bg-red-500'}`} />
          </div>
          <button
            onClick={() => setScrambleMode(!scrambleMode)}
            className={`relative w-12 h-6 rounded-full transition-colors ${
              scrambleMode ? 'bg-teal-500' : 'bg-gray-600'
            }`}
          >
            <span
              className={`absolute top-1 w-4 h-4 rounded-full bg-white transition-transform ${
                scrambleMode ? 'left-7' : 'left-1'
              }`}
            />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {messages.map((msg, i) => (
            <div key={i} className={`${msg.role === 'user' ? 'text-right' : ''}`}>
              <div className={`inline-block max-w-[80%] p-3 rounded-lg ${
                msg.role === 'user'
                  ? 'bg-blue-600 text-white'
                  : msg.role === 'error'
                  ? 'bg-red-900 text-red-200'
                  : 'bg-gray-800 text-gray-100'
              }`}>
                <div className="prose prose-sm prose-invert max-w-none">
                  <ReactMarkdown>{scrambleMode ? scrambleText(msg.content) : msg.content}</ReactMarkdown>
                </div>
                {msg.streaming && <span className="animate-pulse">|</span>}
              </div>
            </div>
          ))}
          <div ref={chatEndRef} />
        </div>

        <div className="p-4 border-t border-gray-800">
          <div className="flex gap-2">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyPress={(e) => e.key === 'Enter' && sendMessage()}
              placeholder="Ask about the voice memos..."
              className="flex-1 bg-gray-800 border border-gray-700 rounded-lg px-4 py-2 focus:outline-none focus:border-blue-500"
              disabled={isLoading}
            />
            <button
              onClick={sendMessage}
              disabled={isLoading || !isConnected}
              className="bg-blue-600 hover:bg-blue-700 disabled:bg-gray-700 px-4 py-2 rounded-lg font-medium"
            >
              {isLoading ? '...' : 'Send'}
            </button>
          </div>
        </div>
      </div>

      {/* Tool Trace Panel - Right */}
      <div className="w-1/2 flex flex-col bg-slate-900">
        <div className="p-4 border-b border-slate-700/50">
          <h2 className="text-lg font-semibold text-slate-300">Tool Trace</h2>
        </div>

        <div className="flex-1 overflow-y-auto p-4">
          {apiRounds.length === 0 && !isLoading && (
            <p className="text-slate-500 text-sm">Tool calls will appear here...</p>
          )}

          {/* Timeline */}
          <div className="relative">
            {apiRounds.map((round, roundIdx) => (
              <div key={roundIdx} className="relative pl-8 pb-6">
                {/* Timeline line */}
                {roundIdx < apiRounds.length - 1 && (
                  <div className="absolute left-[9px] top-5 bottom-0 w-0.5 bg-slate-700" />
                )}

                {/* Timeline dot */}
                <div className={`absolute left-0 top-1 w-5 h-5 rounded-full border-2 transition-all ${
                  round.loading
                    ? 'border-blue-400 bg-blue-400/20 animate-pulse'
                    : 'border-teal-500 bg-teal-500'
                }`} />

                {/* Round header */}
                <div className="text-xs text-slate-500 mb-3 font-medium">
                  Round {roundIdx + 1} {round.loading && <span className="text-blue-400">(loading...)</span>}
                </div>

                {/* Tool calls in this round - grouped cards */}
                <div className="space-y-2">
                  {round.tools.map((tool, toolIdx) => (
                    <div
                      key={toolIdx}
                      className="bg-slate-800/50 border border-slate-700/50 rounded-lg p-3 shadow-sm"
                    >
                      {/* Call */}
                      <div className="flex items-center gap-2">
                        <span className="text-slate-400 text-xs">●</span>
                        <span className="text-slate-200 text-sm">{formatToolCall(tool.name, tool.args)}</span>
                      </div>
                      {/* Result */}
                      {tool.result !== null ? (
                        <div className="flex items-center gap-2 mt-1.5 ml-4">
                          <span className="text-teal-400 text-xs">└─</span>
                          <span className="text-teal-400">✓</span>
                          <span className="text-teal-300 text-sm">{formatToolResult(tool.name, tool.result)}</span>
                          <span className="text-slate-500 text-xs">{tool.duration}ms</span>
                        </div>
                      ) : (
                        <div className="flex items-center gap-2 mt-1.5 ml-4">
                          <span className="text-slate-600 text-xs">└─</span>
                          <span className="text-slate-500 text-sm animate-pulse">Processing...</span>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            ))}

            {/* Loading indicator for next round */}
            {isLoading && apiRounds.length > 0 && !apiRounds[apiRounds.length - 1]?.loading && (
              <div className="relative pl-8">
                <div className="absolute left-0 top-1 w-5 h-5 rounded-full border-2 border-slate-600 bg-slate-800 animate-pulse" />
                <div className="text-sm text-slate-500">Thinking...</div>
              </div>
            )}
          </div>

          <div ref={toolEndRef} />
        </div>
      </div>
    </div>
  )
}

export default App
