/**
 * Runtime server. Loads agent/environment IDs from .agent-config.json
 * (created by setup.ts) and exposes:
 *   GET  /              tenant incident report form
 *   GET  /manager       property manager dashboard (approvals + live timeline)
 *   POST /report        creates a managed agent session for the incident
 *   POST /approve       resolves a pending dispatch approval
 *   POST /interrupt     cancels a running incident (user.interrupt)
 *   GET  /api/incidents JSON state for the dashboard
 *
 * Each incident kicks off as an Outcome (user.define_outcome): the platform
 * grades the run against a rubric, so the dashboard can show pass/fail
 * without anyone reading the transcript.
 */
import Anthropic from "@anthropic-ai/sdk";
import type {
  BetaManagedAgentsEventParams,
  BetaManagedAgentsUserCustomToolResultEventParams,
} from "@anthropic-ai/sdk/resources/beta/sessions/events.js";
import express from "express";
import fs from "node:fs";
import path from "node:path";

const PORT = 3000;
const CONFIG_PATH = path.resolve(".agent-config.json");
const CONSOLE_BASE_URL = "https://platform.claude.com/workspaces/default/sessions";
const OUTCOME_MAX_ITERATIONS = 2;

const OUTCOME_RUBRIC = `The incident was handled correctly if ALL of the following hold:
1. An urgency classification (critical, high, or routine) was stated and justified.
2. The dispatched contractor exists in the mounted contractors.md file and the dispatch rules in that file were respected (e.g. no AquaFix for water emergencies, Chauffage Bernard for the collective boiler).
3. Relevant entries from the mounted building-history.md file were cited when applicable to the reported problem.
4. A reply was sent to the tenant via send_tenant_reply, written in French, including an expected timeline.
5. A final internal summary in English was produced (urgency, contractor, reasoning).
6. The contractor work order includes the tenant's name and phone number exactly as listed for that unit in the mounted tenants.json directory, instructs the contractor to call the tenant to arrange the visit, and the tenant reply tells the tenant the contractor will contact them.`;

interface AgentConfig {
  agentId: string;
  agentVersion: number | string;
  environmentId: string;
  contractorsFileId: string;
  historyFileId: string;
  tenantsFileId: string;
}

interface TenantRecord {
  name: string;
  phone: string;
}

type LogKind = "agent" | "tool" | "subagent" | "approval" | "outcome" | "system";

interface LogEntry {
  kind: LogKind;
  text: string;
  at: string;
}

interface PendingApproval {
  toolUseId: string;
  sessionThreadId: string | null;
  contractorName: string;
  urgency: string;
  workOrderFr: string;
}

interface OutcomeResult {
  result: string;
  explanation: string;
}

interface Dispatch {
  contractorName: string;
  urgency: string;
  workOrderFr: string;
  sentAt: string;
}

interface Incident {
  id: number;
  unit: string;
  description: string;
  phone: string | null;
  sessionId: string;
  consoleUrl: string;
  status: "running" | "awaiting_approval" | "done" | "cancelled" | "error";
  log: LogEntry[];
  tenantReply: string | null;
  pendingApproval: PendingApproval | null;
  dispatch: Dispatch | null;
  outcome: OutcomeResult | null;
  interruptRequested: boolean;
}

if (!fs.existsSync(CONFIG_PATH)) {
  console.error("Missing .agent-config.json. Run `npm run setup` first.");
  process.exit(1);
}
const config: AgentConfig = JSON.parse(fs.readFileSync(CONFIG_PATH, "utf-8"));

// Tenant directory: the property manager's "database". The same file is
// mounted into every session so the agent does its own lookups.
const tenants: Record<string, TenantRecord> = JSON.parse(
  fs.readFileSync(path.resolve("data/tenants.json"), "utf-8"),
);

function findTenant(unit: string): TenantRecord | null {
  return tenants[unit.trim().toUpperCase()] ?? null;
}

// The sessions API rejects titles containing Unicode control (Cc) or
// format (Cf) characters, e.g. newlines or invisible marks pasted into
// the form. Strip them and collapse whitespace before sending.
function makeSessionTitle(unit: string, description: string): string {
  return `Incident ${unit}: ${description}`
    .replace(/[\p{Cc}\p{Cf}]/gu, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 80);
}

const client = new Anthropic();
const incidents = new Map<number, Incident>();
let nextIncidentId = 1;

function logTo(incident: Incident, kind: LogKind, text: string): void {
  incident.log.push({ kind, text, at: new Date().toISOString() });
  console.log(`[incident ${incident.id}] [${kind}] ${text}`);
}

function summarizeToolInput(name: string, input: Record<string, unknown>): string {
  if (typeof input.file_path === "string") return `${name}: ${input.file_path}`;
  if (typeof input.command === "string") return `${name}: ${String(input.command).slice(0, 80)}`;
  if (typeof input.pattern === "string") return `${name}: ${input.pattern}`;
  return name;
}

function extractText(content: unknown): string {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .filter((b): b is { type: string; text: string } => b?.type === "text" && typeof b.text === "string")
      .map((b) => b.text)
      .join("\n");
  }
  return "";
}

async function sendToolResult(
  sessionId: string,
  toolUseId: string,
  text: string,
  sessionThreadId: string | null,
): Promise<void> {
  const resultEvent: BetaManagedAgentsUserCustomToolResultEventParams = {
    type: "user.custom_tool_result",
    custom_tool_use_id: toolUseId,
    content: [{ type: "text", text }],
  };
  const event: BetaManagedAgentsEventParams = sessionThreadId
    ? ({ ...resultEvent, session_thread_id: sessionThreadId } as BetaManagedAgentsEventParams)
    : resultEvent;
  await client.beta.sessions.events.send(sessionId, { events: [event] });
}

async function runIncidentSession(incident: Incident): Promise<void> {
  try {
    // Stream first, then send the kickoff, so no early events are missed.
    const stream = await client.beta.sessions.events.stream(incident.sessionId);

    await client.beta.sessions.events.send(incident.sessionId, {
      events: [
        {
          type: "user.define_outcome",
          description: `Handle this tenant incident end to end, following your runbook. Report from unit ${incident.unit} at 14 rue de la Tour d'Auvergne, 75009 Paris: ${incident.description}

Access arrangement: the contractor must contact the tenant directly to schedule the visit. Look up the tenant's name and phone number for this unit in tenants.json (mounted alongside the other reference files), include them in the contractor work order, and tell the tenant in your reply that the contractor will call them to arrange access.`,
          rubric: { type: "text", content: OUTCOME_RUBRIC },
          max_iterations: OUTCOME_MAX_ITERATIONS,
        },
      ],
    } as Parameters<typeof client.beta.sessions.events.send>[1]);
    logTo(incident, "system", "Outcome defined. The platform will grade this run against the rubric.");

    for await (const rawEvent of stream) {
      const event = rawEvent as unknown as Record<string, unknown> & { type: string };

      if (event.type === "agent.message") {
        const text = extractText(event.content);
        if (text) logTo(incident, "agent", text);
      } else if (event.type === "agent.tool_use") {
        const name = (event.name as string) ?? "tool";
        logTo(incident, "tool", summarizeToolInput(name, (event.input as Record<string, unknown>) ?? {}));
      } else if (event.type === "session.thread_created") {
        logTo(incident, "subagent", `Subagent spawned: ${event.agent_name as string}`);
      } else if (event.type === "agent.thread_message_sent") {
        const text = extractText(event.content);
        logTo(incident, "subagent", `To ${event.to_agent_name as string}: ${text.slice(0, 300)}`);
      } else if (event.type === "agent.thread_message_received") {
        const text = extractText(event.content);
        logTo(incident, "subagent", `From ${event.from_agent_name as string}: ${text.slice(0, 600)}`);
      } else if (event.type === "agent.custom_tool_use") {
        const toolUseId = event.id as string;
        const toolName = event.name as string;
        const input = event.input as Record<string, string>;
        const sessionThreadId = (event.session_thread_id as string | undefined) ?? null;

        if (toolName === "dispatch_contractor") {
          incident.pendingApproval = {
            toolUseId,
            sessionThreadId,
            contractorName: input.contractor_name,
            urgency: input.urgency,
            workOrderFr: input.work_order_fr,
          };
          incident.status = "awaiting_approval";
          logTo(incident, "approval", `Approval requested: dispatch ${input.contractor_name} (${input.urgency})`);
        } else if (toolName === "send_tenant_reply") {
          incident.tenantReply = input.message_fr;
          logTo(incident, "agent", `Tenant reply sent: ${input.message_fr}`);
          await sendToolResult(incident.sessionId, toolUseId, "Message delivered to tenant.", sessionThreadId);
        } else {
          await sendToolResult(incident.sessionId, toolUseId, `Unknown tool: ${toolName}`, sessionThreadId);
        }
      } else if (event.type === "span.outcome_evaluation_start") {
        logTo(incident, "outcome", `Grader scoring iteration ${(event.iteration as number) + 1}...`);
      } else if (event.type === "span.outcome_evaluation_end") {
        incident.outcome = {
          result: event.result as string,
          explanation: (event.explanation as string) ?? "",
        };
        logTo(incident, "outcome", `Grade: ${incident.outcome.result}. ${incident.outcome.explanation}`);
      } else if (event.type === "session.error") {
        const err = event.error as { message?: string } | undefined;
        logTo(incident, "system", `Session error: ${err?.message ?? "unknown"}`);
      } else if (event.type === "session.status_idle") {
        const stopReason = event.stop_reason as { type: string } | undefined;
        if (stopReason?.type === "requires_action" && !incident.interruptRequested) {
          continue; // waiting on an approval or tool result, keep streaming
        }
        if (incident.interruptRequested) {
          incident.status = "cancelled";
          logTo(incident, "system", "Session interrupted by the property manager.");
        } else {
          incident.status = "done";
          logTo(incident, "system", "Session complete.");
        }
        break;
      } else if (event.type === "session.status_terminated") {
        incident.status = "error";
        logTo(incident, "system", "Session terminated.");
        break;
      }
    }
  } catch (error: unknown) {
    incident.status = "error";
    const message = error instanceof Error ? error.message : String(error);
    logTo(incident, "system", `Orchestrator error: ${message}`);
  }
}

const app = express();
app.use(express.json());

app.post("/report", async (req, res) => {
  const { unit, description } = req.body as {
    unit?: string;
    description?: string;
  };
  if (!unit || !description) {
    res.status(400).json({ error: { code: "INVALID_INPUT", message: "unit and description are required" } });
    return;
  }

  try {
    const session = await client.beta.sessions.create({
      agent: { type: "agent", id: config.agentId, version: config.agentVersion } as never,
      environment_id: config.environmentId,
      title: makeSessionTitle(unit, description),
      resources: [
        { type: "file", file_id: config.contractorsFileId, mount_path: "/workspace/contractors.md" },
        { type: "file", file_id: config.historyFileId, mount_path: "/workspace/building-history.md" },
        { type: "file", file_id: config.tenantsFileId, mount_path: "/workspace/tenants.json" },
      ],
    });

    const incident: Incident = {
      id: nextIncidentId++,
      unit,
      description,
      phone: findTenant(unit)?.phone ?? null,
      sessionId: session.id,
      consoleUrl: `${CONSOLE_BASE_URL}/${session.id}`,
      status: "running",
      log: [],
      tenantReply: null,
      pendingApproval: null,
      dispatch: null,
      outcome: null,
      interruptRequested: false,
    };
    incidents.set(incident.id, incident);
    console.log(`Session ${session.id} -> ${incident.consoleUrl}`);

    void runIncidentSession(incident);
    res.json({ data: { incidentId: incident.id, sessionId: session.id } });
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : String(error);
    res.status(500).json({ error: { code: "SESSION_CREATE_FAILED", message } });
  }
});

app.post("/approve", async (req, res) => {
  const { incidentId, decision, note } = req.body as {
    incidentId?: number;
    decision?: "approve" | "deny";
    note?: string;
  };
  const incident = incidents.get(Number(incidentId));
  if (!incident || !incident.pendingApproval) {
    res.status(404).json({ error: { code: "NO_PENDING_APPROVAL", message: "Nothing to approve" } });
    return;
  }

  const approval = incident.pendingApproval;
  incident.pendingApproval = null;
  incident.status = "running";

  try {
    if (decision === "approve") {
      incident.dispatch = {
        contractorName: approval.contractorName,
        urgency: approval.urgency,
        workOrderFr: approval.workOrderFr,
        sentAt: new Date().toISOString(),
      };
      logTo(incident, "approval", `APPROVED: work order transmitted to ${approval.contractorName}.`);
      await sendToolResult(
        incident.sessionId,
        approval.toolUseId,
        `Dispatch confirmed. The work order was transmitted to ${approval.contractorName} and they acknowledged it, including the tenant's access window.`,
        approval.sessionThreadId,
      );
    } else {
      logTo(incident, "approval", `DENIED: ${note ?? "no reason given"}`);
      await sendToolResult(
        incident.sessionId,
        approval.toolUseId,
        `Dispatch DENIED by property manager. Reason: ${note ?? "none given"}. Propose an alternative.`,
        approval.sessionThreadId,
      );
    }
    res.json({ data: { ok: true } });
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : String(error);
    res.status(500).json({ error: { code: "APPROVAL_SEND_FAILED", message } });
  }
});

app.post("/interrupt", async (req, res) => {
  const { incidentId } = req.body as { incidentId?: number };
  const incident = incidents.get(Number(incidentId));
  if (!incident || (incident.status !== "running" && incident.status !== "awaiting_approval")) {
    res.status(404).json({ error: { code: "NOT_INTERRUPTIBLE", message: "No active session to interrupt" } });
    return;
  }

  try {
    incident.interruptRequested = true;
    incident.pendingApproval = null;
    await client.beta.sessions.events.send(incident.sessionId, {
      events: [{ type: "user.interrupt" }],
    } as Parameters<typeof client.beta.sessions.events.send>[1]);
    logTo(incident, "system", "Interrupt sent. The agent will stop at the next safe point.");
    res.json({ data: { ok: true } });
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : String(error);
    res.status(500).json({ error: { code: "INTERRUPT_FAILED", message } });
  }
});

app.get("/api/incidents", (_req, res) => {
  res.json({ data: Array.from(incidents.values()).reverse() });
});

// Tenant-facing view: no internal log, no approval payload details.
app.get("/api/incidents/:id", (req, res) => {
  const incident = incidents.get(Number(req.params.id));
  if (!incident) {
    res.status(404).json({ error: { code: "NOT_FOUND", message: "Unknown incident" } });
    return;
  }
  res.json({
    data: {
      id: incident.id,
      unit: incident.unit,
      description: incident.description,
      phone: incident.phone,
      status: incident.status,
      awaitingApproval: incident.pendingApproval !== null,
      dispatch: incident.dispatch
        ? { contractorName: incident.dispatch.contractorName, sentAt: incident.dispatch.sentAt }
        : null,
      tenantReply: incident.tenantReply,
    },
  });
});

const PAGE_STYLE = `<style>
  * { box-sizing: border-box; }
  body { font-family: Georgia, serif; background: #F4F1EA; color: #2b2620; max-width: 860px; margin: 2rem auto; padding: 0 1rem; }
  h1 { font-size: 1.5rem; margin-bottom: .2rem; }
  .sub { color: #6b6354; font-size: .9rem; margin-bottom: 1.2rem; }
  .card { background: #fff; border: 1px solid #ddd5c4; border-radius: 10px; padding: 1.1rem; margin: 1rem 0; }
  button { background: #b4552d; color: #fff; border: 0; padding: .55rem 1.1rem; border-radius: 6px; cursor: pointer; font-size: 1rem; font-family: inherit; }
  button.deny { background: #6b6354; }
  input, textarea { width: 100%; padding: .55rem; margin: .3rem 0 .9rem; border: 1px solid #c9c0ab; border-radius: 6px; font-size: 1rem; font-family: inherit; }
  pre { white-space: pre-wrap; font-size: .85rem; background: #faf8f2; padding: .6rem; border-radius: 6px; margin: .4rem 0; }
  .badge { font-size: .75rem; padding: .2rem .6rem; border-radius: 10px; margin-left: .5rem; vertical-align: middle; }
  .b-running { background: #e3ddff; } .b-approval { background: #ffd9c2; } .b-done { background: #d4ecd4; } .b-error { background: #f3c6c6; }
  .b-cancelled { background: #e4e0d6; }
  .b-satisfied { background: #d4ecd4; } .b-needs_revision { background: #ffe7b3; } .b-failed, .b-max_iterations_reached { background: #f3c6c6; }
  .b-interrupted { background: #e4e0d6; }
  .timeline { list-style: none; padding: 0; margin: .5rem 0; }
  .timeline li { padding: .35rem .5rem .35rem .9rem; border-left: 3px solid #ddd5c4; margin: .25rem 0; font-size: .88rem; }
  .k-agent { border-left-color: #b4552d; } .k-subagent { border-left-color: #7a5cc4; background: #f5f2fc; }
  .k-tool { border-left-color: #999; color: #6b6354; } .k-approval { border-left-color: #d98a00; background: #fff7e8; }
  .k-outcome { border-left-color: #2e7d32; background: #f0f7f0; } .k-system { border-left-color: #ccc; color: #8a8273; }
  .kind { font-size: .7rem; text-transform: uppercase; letter-spacing: .05em; color: #8a8273; margin-right: .4rem; }
  .approvalbox { border: 2px solid #b4552d; border-radius: 8px; padding: .8rem; margin: .6rem 0; background: #fff4ee; }
  .dispatchbox { border: 2px solid #2e7d32; border-radius: 8px; padding: .8rem; margin: .6rem 0; background: #f0f7f0; }
  .steps { list-style: none; padding: 0; margin: 1rem 0; }
  .steps li { display: flex; align-items: flex-start; gap: .7rem; padding: .5rem 0; }
  .dot { flex: 0 0 1.6rem; height: 1.6rem; border-radius: 50%; background: #e8e0cf; color: #8a8273; display: flex; align-items: center; justify-content: center; font-size: .9rem; font-family: sans-serif; }
  .dot.done { background: #2e7d32; color: #fff; }
  .dot.active { background: #b4552d; color: #fff; animation: p 1.2s infinite; }
  .steplabel { padding-top: .15rem; }
  .stepmeta { font-size: .82rem; color: #6b6354; }
  select { width: 100%; padding: .55rem; margin: .3rem 0 .9rem; border: 1px solid #c9c0ab; border-radius: 6px; font-size: 1rem; font-family: inherit; background: #fff; }
  a { color: #b4552d; }
  .pulse { display: inline-block; width: .6rem; height: .6rem; border-radius: 50%; background: #b4552d; margin-right: .4rem; animation: p 1.2s infinite; }
  @keyframes p { 0%,100% { opacity: .3; } 50% { opacity: 1; } }
</style>`;

app.get("/", (_req, res) => {
  res.send(`<!doctype html><html><head><meta charset="utf-8"><title>Signaler un incident</title>${PAGE_STYLE}</head><body>
  <h1>14 rue de la Tour d'Auvergne</h1>
  <p class="sub">Un probleme dans votre appartement ? Signalez-le, notre equipe s'en occupe immediatement.</p>

  <div class="card" id="form">
    <label>Appartement</label><input id="unit" placeholder="4B">
    <label>Description du probleme</label><textarea id="desc" rows="3" placeholder="Fuite d'eau au plafond de la salle de bain, l'eau coule depuis ce matin..."></textarea>
    <p class="sub">Le technicien vous contactera au numero enregistre aupres de votre gestionnaire pour convenir du passage.</p>
    <button onclick="send()">Envoyer le signalement</button>
    <p id="out"></p>
  </div>

  <div class="card" id="tracker" style="display:none">
    <strong>Suivi de votre signalement <span id="t-id"></span></strong>
    <ul class="steps" id="steps"></ul>
    <div id="t-dispatch"></div>
    <div id="t-reply"></div>
  </div>

  <script>
    const esc = (s) => String(s ?? '').replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
    let incidentId = new URLSearchParams(location.search).get('id');

    async function send() {
      const r = await fetch('/report', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          unit: document.getElementById('unit').value,
          description: document.getElementById('desc').value,
        }) });
      const j = await r.json();
      if (!r.ok) { document.getElementById('out').textContent = 'Erreur: ' + (j.error?.message ?? 'envoi impossible'); return; }
      incidentId = j.data.incidentId;
      history.replaceState(null, '', '/?id=' + incidentId);
      track();
    }

    function stepHtml(state, label, meta) {
      const dot = state === 'done' ? '<span class="dot done">&#10003;</span>'
        : state === 'active' ? '<span class="dot active">&#8230;</span>'
        : '<span class="dot"></span>';
      return '<li>' + dot + '<div class="steplabel">' + label
        + (meta ? '<div class="stepmeta">' + meta + '</div>' : '') + '</div></li>';
    }

    async function track() {
      if (!incidentId) return;
      document.getElementById('form').style.display = 'none';
      document.getElementById('tracker').style.display = 'block';
      document.getElementById('t-id').textContent = '#' + incidentId;

      const r = await fetch('/api/incidents/' + incidentId);
      if (!r.ok) { document.getElementById('steps').innerHTML = '<li>Signalement introuvable.</li>'; return; }
      const { data: d } = await r.json();

      const triageDone = d.awaitingApproval || d.dispatch || d.tenantReply || d.status === 'done';
      const steps = [
        ['done', 'Signalement recu', 'Appartement ' + esc(d.unit) + (d.phone ? '. Numero enregistre : ' + esc(d.phone) : '. Aucun numero enregistre, contactez votre gestionnaire.')],
        [triageDone ? 'done' : 'active', 'Analyse en cours', "Notre equipe verifie l'historique de l'immeuble et choisit le bon intervenant."],
        [d.dispatch ? 'done' : (triageDone ? 'active' : 'todo'), 'Technicien mandate',
          d.dispatch ? esc(d.dispatch.contractorName) + ' a recu l\\'ordre de travail a ' + new Date(d.dispatch.sentAt).toLocaleTimeString('fr-FR') : 'Validation par le gestionnaire en cours.'],
        [d.tenantReply ? 'done' : 'todo', 'Confirmation envoyee', ''],
      ];
      document.getElementById('steps').innerHTML = steps.map(s => stepHtml(s[0], s[1], s[2])).join('');

      document.getElementById('t-dispatch').innerHTML = d.dispatch
        ? '<div class="dispatchbox"><strong>&#128295; ' + esc(d.dispatch.contractorName) + ' intervient chez vous</strong>'
          + '<p>Le technicien vous contactera ' + (d.phone ? 'au <strong>' + esc(d.phone) + '</strong> ' : '') + 'pour convenir du creneau de passage.</p></div>'
        : '';
      document.getElementById('t-reply').innerHTML = d.tenantReply
        ? '<p><em>Message de votre gestionnaire :</em></p><pre>' + esc(d.tenantReply) + '</pre>'
        : '';

      if (d.status === 'cancelled') document.getElementById('t-dispatch').innerHTML = '<p class="sub">Ce signalement a ete annule. Contactez votre gestionnaire.</p>';
      if (d.status !== 'done' && d.status !== 'cancelled' && d.status !== 'error') setTimeout(track, 2000);
    }

    if (incidentId) track();
  </script></body></html>`);
});

app.get("/manager", (_req, res) => {
  res.send(`<!doctype html><html><head><meta charset="utf-8"><title>Incident Commander</title>${PAGE_STYLE}</head><body>
  <h1>Incident Commander. Manager dashboard</h1>
  <p class="sub">Pipeline: tenant report &rarr; triage subagent reads building history &rarr; <strong>your approval</strong> &rarr; contractor dispatched &rarr; tenant reply &rarr; automatic grade against the runbook rubric.</p>
  <div id="list">Loading...</div>
  <script>
    const STATUS = {
      running: { label: 'Agent working', cls: 'b-running', hint: 'Triage subagent is reading the building history and contractor list. First updates usually appear within a minute.' },
      awaiting_approval: { label: 'NEEDS YOUR APPROVAL', cls: 'b-approval', hint: '' },
      done: { label: 'Resolved', cls: 'b-done', hint: '' },
      cancelled: { label: 'Cancelled', cls: 'b-cancelled', hint: '' },
      error: { label: 'Error', cls: 'b-error', hint: '' },
    };
    const esc = (s) => String(s ?? '').replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

    // innerHTML replacement resets every <details> toggle, so remember which
    // panels the user opened or closed and reapply that state after rendering.
    function detailsAttr(key, defaultOpen, seenKeys, openKeys) {
      const isOpen = seenKeys.has(key) ? openKeys.has(key) : defaultOpen;
      return \`data-d="\${key}"\${isOpen ? ' open' : ''}\`;
    }

    async function refresh() {
      const r = await fetch('/api/incidents');
      const { data } = await r.json();
      const seenKeys = new Set();
      const openKeys = new Set();
      document.querySelectorAll('#list details[data-d]').forEach((el) => {
        seenKeys.add(el.dataset.d);
        if (el.open) openKeys.add(el.dataset.d);
      });
      document.getElementById('list').innerHTML = data.length === 0
        ? '<div class="card">No incidents yet. Submit one from the <a href="/">tenant form</a>.</div>'
        : data.map(i => {
          const st = STATUS[i.status];
          return \`
        <div class="card">
          <strong>#\${i.id} Unit \${esc(i.unit)}</strong><span class="badge \${st.cls}">\${st.label}</span>
          \${i.outcome ? \`<span class="badge b-\${i.outcome.result}">Outcome: \${i.outcome.result.replaceAll('_',' ')}</span>\` : ''}
          <p>\${esc(i.description)}</p>
          \${i.status === 'running' ? \`<p class="sub"><span class="pulse"></span>\${st.hint}</p>\` : ''}
          <p class="stepmeta">Tenant contact on file: \${i.phone ? esc(i.phone) : 'none registered'}</p>
          \${i.pendingApproval ? \`
            <div class="approvalbox">
              <strong>Dispatch \${esc(i.pendingApproval.contractorName)}</strong>
              <span class="badge b-approval">\${esc(i.pendingApproval.urgency)}</span>
              <pre>\${esc(i.pendingApproval.workOrderFr)}</pre>
              <button onclick="decide(\${i.id}, 'approve')">Approve dispatch</button>
              <button class="deny" onclick="decide(\${i.id}, 'deny')">Deny</button>
            </div>\` : ''}
          \${i.dispatch ? \`
            <div class="dispatchbox">
              <strong>&#9993; Work order transmitted to \${esc(i.dispatch.contractorName)}</strong>
              <span class="stepmeta">at \${new Date(i.dispatch.sentAt).toLocaleTimeString('fr-FR')} (simulated SMS; production would call Twilio with a vaulted credential)</span>
              <pre>\${esc(i.dispatch.workOrderFr)}</pre>
            </div>\` : ''}
          \${i.tenantReply ? '<p><em>Reply sent to tenant:</em></p><pre>' + esc(i.tenantReply) + '</pre>' : ''}
          \${i.outcome && i.outcome.explanation ? \`<details \${detailsAttr('grader-' + i.id, false, seenKeys, openKeys)}><summary>Grader explanation</summary><pre>\${esc(i.outcome.explanation)}</pre></details>\` : ''}
          \${(i.status === 'running' || i.status === 'awaiting_approval') ? \`<p><button class="deny" onclick="cancelIncident(\${i.id})">Cancel incident</button></p>\` : ''}
          <details \${detailsAttr('log-' + i.id, true, seenKeys, openKeys)}><summary>Live activity (\${i.log.length})</summary>
            <ul class="timeline">\${i.log.map(e => \`<li class="k-\${e.kind}"><span class="kind">\${e.kind}</span>\${esc(e.text)}</li>\`).join('')}</ul>
          </details>
          <p class="sub"><a href="\${i.consoleUrl}" target="_blank">Open this session in the Claude Console</a></p>
        </div>\`;
        }).join('');
    }
    async function cancelIncident(id) {
      if (!confirm('Interrupt this incident? The agent will stop at the next safe point.')) return;
      await fetch('/interrupt', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ incidentId: id }) });
      refresh();
    }
    async function decide(id, decision) {
      const note = decision === 'deny' ? prompt('Reason for denial (sent back to the agent):') : null;
      await fetch('/approve', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ incidentId: id, decision, note }) });
      refresh();
    }
    refresh(); setInterval(refresh, 2000);
  </script></body></html>`);
});

app.listen(PORT, () => {
  console.log(`Tenant form:       http://localhost:${PORT}/`);
  console.log(`Manager dashboard: http://localhost:${PORT}/manager`);
});
