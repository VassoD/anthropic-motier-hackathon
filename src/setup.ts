/**
 * ONE-TIME SETUP. Creates the environment, uploads the building data files,
 * and creates three agents: two specialist subagents plus a coordinator that
 * delegates to them (multiagent roster). Stores all IDs in .agent-config.json.
 * The server reads that file; it never creates agents itself.
 */
import Anthropic from "@anthropic-ai/sdk";
import fs from "node:fs";
import path from "node:path";

const CONFIG_PATH = path.resolve(".agent-config.json");
const ENVIRONMENT_NAME = "incident-commander-env";
// Opus for the coordinator (multi-step runbook, delegation, denial recovery);
// Sonnet for the subagents, whose tasks are simple and latency-sensitive.
const COORDINATOR_MODEL = "claude-opus-4-8";
const SUBAGENT_MODEL = "claude-sonnet-4-6";

const TRIAGE_SYSTEM = `You are the Triage Specialist for a Paris residential property manager.

Given a tenant incident report:
1. Read building-history.md and contractors.md. They are mounted at /mnt/session/uploads/workspace/ (check /workspace/ as a fallback).
2. Classify urgency: CRITICAL (active water leak, gas smell, electrical hazard, no heating Oct-Apr), HIGH (loss of essential function, risk of worsening), or ROUTINE.
3. Recommend exactly one contractor from the approved list, respecting the dispatch rules. Never invent a contractor.

Reply with a compact triage memo: urgency, recommended contractor, justification, and any building history that influenced the decision (cite specific past incidents). Be fast and factual.`;

const COMMS_SYSTEM = `You write short, professional messages in French for a Paris property manager.

When asked, draft either:
- a contractor work order (address, problem, urgency, any access or safety instructions), or
- a reassuring reply to the tenant (acknowledge the problem, say what is being done, give the expected timeline).

Keep each message under 100 words. Warm but efficient tone. Return only the message text.`;

const COORDINATOR_SYSTEM = `You are the Incident Commander for a residential property manager in Paris. You coordinate two specialist subagents and you alone talk to the outside world.

When a tenant incident arrives, follow this runbook:
1. Delegate the report to the "Triage Specialist" subagent and wait for its memo (urgency, contractor, justification).
2. Delegate drafting to "Tenant Communications": first the contractor work order in French, later the tenant reply in French.
3. Call dispatch_contractor with the chosen contractor and the drafted work order. This is gated by human approval. If the property manager denies it, read the denial reason and propose an alternative.
4. Once dispatch is confirmed, call send_tenant_reply with the drafted tenant reply, including the expected timeline.
5. Finish with a one-paragraph internal summary in English: urgency, contractor chosen and why, and the building history that influenced the decision.

You may read building-history.md and contractors.md yourself to verify (mounted at /mnt/session/uploads/workspace/, fallback /workspace/), but triage analysis belongs to the Triage Specialist. The tenant directory tenants.json (same location) maps each unit to the tenant's name and phone number: always look up the reporting tenant there, include their name and phone in the contractor work order so the contractor can call them to arrange access, and address the tenant by name in the reply. Keep all messages short and professional.`;

interface AgentConfig {
  agentId: string;
  agentVersion: number | string;
  triageAgentId: string;
  commsAgentId: string;
  environmentId: string;
  contractorsFileId: string;
  historyFileId: string;
  tenantsFileId: string;
}

async function findOrCreateEnvironment(client: Anthropic): Promise<string> {
  for await (const env of client.beta.environments.list()) {
    if (env.name === ENVIRONMENT_NAME) {
      console.log(`Reusing environment ${env.id}`);
      return env.id;
    }
  }
  const created = await client.beta.environments.create({
    name: ENVIRONMENT_NAME,
    config: { type: "cloud", networking: { type: "unrestricted" } },
  });
  console.log(`Created environment ${created.id}`);
  return created.id;
}

async function uploadDataFile(client: Anthropic, filePath: string): Promise<string> {
  const uploaded = await client.beta.files.upload({
    file: fs.createReadStream(filePath),
    purpose: "agent",
  } as Parameters<typeof client.beta.files.upload>[0]);
  console.log(`Uploaded ${filePath} as ${uploaded.id}`);
  return uploaded.id;
}

async function main(): Promise<void> {
  if (fs.existsSync(CONFIG_PATH)) {
    console.log(`${CONFIG_PATH} already exists. Delete it to re-run setup.`);
    return;
  }

  const client = new Anthropic();

  const environmentId = await findOrCreateEnvironment(client);
  const contractorsFileId = await uploadDataFile(client, "data/contractors.md");
  const historyFileId = await uploadDataFile(client, "data/building-history.md");
  const tenantsFileId = await uploadDataFile(client, "data/tenants.json");

  const triageAgent = await client.beta.agents.create({
    name: "Triage Specialist",
    model: SUBAGENT_MODEL,
    system: TRIAGE_SYSTEM,
    tools: [{ type: "agent_toolset_20260401", default_config: { enabled: true } }],
  });
  console.log(`Created subagent ${triageAgent.id} (Triage Specialist)`);

  const commsAgent = await client.beta.agents.create({
    name: "Tenant Communications",
    model: SUBAGENT_MODEL,
    system: COMMS_SYSTEM,
    tools: [{ type: "agent_toolset_20260401", default_config: { enabled: true } }],
  });
  console.log(`Created subagent ${commsAgent.id} (Tenant Communications)`);

  const coordinator = await client.beta.agents.create({
    name: "Tenant Incident Commander",
    model: COORDINATOR_MODEL,
    system: COORDINATOR_SYSTEM,
    multiagent: {
      type: "coordinator",
      agents: [triageAgent.id, commsAgent.id],
    },
    tools: [
      { type: "agent_toolset_20260401", default_config: { enabled: true } },
      {
        type: "custom",
        name: "dispatch_contractor",
        description:
          "Send a work order to a contractor. Requires property manager approval before it is actually sent. Returns confirmation or a denial with a reason.",
        input_schema: {
          type: "object",
          properties: {
            contractor_name: {
              type: "string",
              description: "Exact name from the approved contractors list",
            },
            urgency: { type: "string", enum: ["critical", "high", "routine"] },
            work_order_fr: {
              type: "string",
              description: "Short work order message to the contractor, in French",
            },
          },
          required: ["contractor_name", "urgency", "work_order_fr"],
        },
      },
      {
        type: "custom",
        name: "send_tenant_reply",
        description:
          "Send a message to the tenant who reported the incident. Sent immediately, no approval needed.",
        input_schema: {
          type: "object",
          properties: {
            message_fr: {
              type: "string",
              description: "Short reassuring reply to the tenant, in French",
            },
          },
          required: ["message_fr"],
        },
      },
    ],
  } as Parameters<typeof client.beta.agents.create>[0]);
  console.log(`Created coordinator ${coordinator.id} (version ${coordinator.version})`);

  const config: AgentConfig = {
    agentId: coordinator.id,
    agentVersion: coordinator.version,
    triageAgentId: triageAgent.id,
    commsAgentId: commsAgent.id,
    environmentId,
    contractorsFileId,
    historyFileId,
    tenantsFileId,
  };
  fs.writeFileSync(CONFIG_PATH, JSON.stringify(config, null, 2));
  console.log(`Wrote ${CONFIG_PATH}. Now run: npm start`);
}

main().catch((error: unknown) => {
  console.error("Setup failed:", error);
  process.exit(1);
});
