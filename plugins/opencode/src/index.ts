// OpenCode entry point. One default export serves both plugin generations: V2 reads `id` and `setup`,
// and V1 (1.18.29 or newer) reads `server`.
import { Bridge, type Launch, type Runner, cliRunner, forProject, promptText, resolveLaunch, summaryText } from "./core.ts"

const SERVER = "kanerva"

/** V1 has no `cwd` for MCP servers, so a shell changes directory first. */
function server(launch: Launch) {
  const start = launch.cwd ? ["sh", "-c", 'cd "$1" && shift && exec "$@"', "sh", launch.cwd] : []
  return { type: "local", command: [...start, ...launch.command, "mcp"], environment: launch.environment }
}

export async function setupV2(ctx: any, run: Runner, launch: Launch) {
  const bridge = new Bridge(run, ctx.location.directory, (sessionID, text) => ctx.session.synthetic({ sessionID, text }))
  await ctx.mcp.transform((editor: any) => {
    // codemode off: the model calls memory_search directly instead of scripting it inside `execute`.
    editor.set(SERVER, { ...server(launch), codemode: false })
  })
  await ctx.session.hook("prompt", async (event: any) => {
    await bridge.prompt(event.sessionID, event.prompt?.text ?? "")
  })
  await ctx.session.hook("context", (event: any) => {
    const text = bridge.system(event.sessionID)
    if (text) event.system.push({ type: "text", text })
  })
  await ctx.session.hook("compaction", (event: any) => {
    bridge.compacting(event.sessionID)
  })
  await ctx.tool.hook("execute.after", (event: any) => {
    if (event.status === "completed") {
      bridge.toolAfter(event.sessionID, event.tool, event.input, { ...event.result, exit_code: event.result?.metadata?.exit })
    }
  })
  const controller = new AbortController()
  void (async () => {
    const events = ctx.event.subscribe({
      types: ["session.created", "session.idle", "session.execution.succeeded", "session.deleted", "session.compaction.ended"],
      signal: controller.signal,
    })
    for await (const event of events) {
      const sessionID = event.data?.sessionID
      if (!sessionID) continue
      // V2 serves every project from one process and sends each plugin instance the events of all of them, so a
      // session starts here with its first prompt, which only its own project's instance is given.
      if (event.type === "session.created" && event.data.parentID) bridge.subagent(sessionID)
      // A plugin on V2 sees a finished run as `session.execution.succeeded`; 2.2.4 does not pass it `session.idle`.
      if (event.type === "session.idle" || event.type === "session.execution.succeeded") bridge.idle(sessionID)
      if (event.type === "session.deleted") bridge.close(sessionID)
      if (event.type === "session.compaction.ended") bridge.compacted(sessionID, event.data.summary ?? event.data.text ?? "")
    }
  })().catch(() => {})
  return async () => {
    controller.abort()
    await bridge.flush()
  }
}

export async function serverV1({ client, directory }: any, run: Runner, launch: Launch) {
  const turns = new Map<string, { agent?: string; model?: unknown }>()
  const bridge = new Bridge(run, directory, (id, text) =>
    client.session.promptAsync({ path: { id }, body: { ...turns.get(id), parts: [{ type: "text", text, synthetic: true }] } }),
  )
  return {
    config: async (config: any) => {
      config.mcp ??= {}
      config.mcp[SERVER] ??= { ...server(launch), enabled: true }
    },
    event: async ({ event }: any) => {
      const properties = event.properties ?? {}
      const sessionID = properties.sessionID ?? properties.info?.id
      if (!sessionID) return
      if (event.type === "session.created") {
        if (properties.info?.parentID) bridge.subagent(sessionID)
        bridge.adopt(sessionID)
        await bridge.sessionStart(sessionID)
      }
      if (event.type === "session.idle") bridge.idle(sessionID)
      if (event.type === "session.deleted") {
        bridge.close(sessionID)
        turns.delete(sessionID)
      }
      if (event.type === "session.compacted") {
        const messages = await client?.session?.messages?.({ path: { id: sessionID } }).catch(() => undefined)
        bridge.compacted(sessionID, summaryText(messages?.data))
      }
    },
    "chat.message": async (input: any, output: any) => {
      turns.set(input.sessionID, { agent: input.agent, model: input.model })
      await bridge.prompt(input.sessionID, promptText(output.parts))
    },
    "experimental.chat.system.transform": async (input: any, output: any) => {
      const text = input.sessionID ? bridge.system(input.sessionID) : ""
      if (text) output.system.push(text)
    },
    "tool.execute.after": async (input: any, output: any) => {
      bridge.toolAfter(input.sessionID, input.tool, input.args, { stdout: output.output, exit_code: output.metadata?.exit })
    },
    "experimental.session.compacting": async (input: any) => {
      bridge.compacting(input.sessionID)
    },
    dispose: async () => {
      await bridge.flush()
    },
  }
}

const launch = resolveLaunch()

export default {
  id: "kanerva",
  setup: (ctx: any) => {
    const project = forProject(launch, ctx.location.directory)
    return setupV2(ctx, cliRunner(project), project)
  },
  server: (input: any) => {
    const project = forProject(launch, input.directory)
    return serverV1(input, cliRunner(project), project)
  },
}
