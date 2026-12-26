import { useEffect, useState } from "react";
import { api, getToken, setToken } from "./api.js";

const DEMO_ACCOUNTS = [
  ["Requester", "employee@acme.test"],
  ["Agent Amit", "amit@acme.test"],
  ["Manager", "manager@acme.test"],
  ["Admin", "admin@acme.test"],
];

function pill(value) {
  const cls = value === "critical" ? "critical" : value === "high" ? "high" : value === "ok" ? "ok" : "";
  return <span className={`pill ${cls}`}>{value || ""}</span>;
}

function slaLabel(ticket) {
  if (!ticket.resolution_due_at) return "—";
  const ms = new Date(ticket.resolution_due_at) - new Date();
  if (ticket.status === "resolved" || ticket.status === "closed") return "met";
  if (ms < 0) return "overdue";
  const minutes = Math.round(ms / 60000);
  if (minutes < 60) return `${minutes}m`;
  return `${Math.round(minutes / 60)}h`;
}

function navItems(role) {
  if (role === "requester") return [["home", "My requests"], ["new", "New request"], ["knowledge", "Knowledge"]];
  if (role === "agent") {
    return [
      ["assigned", "My tickets"], ["unassigned", "Unassigned"], ["queue", "Team queue"],
      ["critical", "Critical"], ["knowledge", "Knowledge"], ["notifications", "Notifications"],
    ];
  }
  if (role === "manager") {
    return [
      ["dashboard", "Dashboard"], ["queue", "All tickets"], ["unassigned", "Unassigned"],
      ["coverage", "Skill coverage"], ["handover", "PTO handover"], ["analytics", "Ask"],
      ["simulate", "Simulate assignment"],
    ];
  }
  return [
    ["dashboard", "Dashboard"], ["admin", "Administration"], ["desks", "Service desks"],
    ["queue", "Tickets"], ["coverage", "Skill coverage"],
  ];
}

function defaultView(role) {
  if (role === "requester") return "home";
  if (role === "agent") return "assigned";
  return "dashboard";
}

export default function App() {
  const [token, setTokenState] = useState(getToken());
  const [user, setUser] = useState(null);
  const [org, setOrg] = useState(null);
  const [agent, setAgent] = useState(null);
  const [desks, setDesks] = useState([]);
  const [view, setView] = useState("home");
  const [ticketId, setTicketId] = useState(null);
  const [error, setError] = useState("");
  const [ready, setReady] = useState(false);

  async function boot(nextToken = token) {
    if (!nextToken) {
      setUser(null);
      setReady(true);
      return;
    }
    try {
      const me = await api("/api/auth/me");
      setUser(me.user);
      setOrg(me.organization);
      setAgent(me.agent);
      setDesks(await api("/api/desks"));
      setView((current) => (current === "home" ? defaultView(me.user.role) : current));
    } catch {
      setToken(null);
      setTokenState(null);
      setUser(null);
    } finally {
      setReady(true);
    }
  }

  useEffect(() => {
    boot();
  }, []);

  async function signIn(email, password) {
    const result = await api("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password, organization: "acme" }),
    });
    setToken(result.token);
    setTokenState(result.token);
    setView(defaultView(result.user.role));
    await boot(result.token);
  }

  function signOut() {
    setToken(null);
    setTokenState(null);
    setUser(null);
    setView("home");
    setTicketId(null);
  }

  function openView(next, id = null) {
    setError("");
    setView(next);
    setTicketId(id);
  }

  if (!ready) return <div className="main muted">Loading…</div>;
  if (!user) return <LoginScreen onSignIn={signIn} />;

  return (
    <div className="shell">
      <aside className="nav">
        <div className="brand">AIGenius</div>
        <div className="muted" style={{ color: "#d9cbbd" }}>{org?.name}</div>
        {navItems(user.role).map(([id, label]) => (
          <button key={id} className={view === id ? "active" : ""} onClick={() => openView(id)}>
            {label}
          </button>
        ))}
        <div className="spacer" />
        <div className="muted" style={{ color: "#d9cbbd" }}>
          {user.name}<br />{user.role}
          {agent ? <><br />{agent.workload_percent}% load</> : null}
        </div>
        <button onClick={signOut}>Sign out</button>
      </aside>
      <main className="main">
        {error ? <p className="error">{error}</p> : null}
        <Workspace
          view={view}
          ticketId={ticketId}
          user={user}
          desks={desks}
          onOpen={openView}
          onError={setError}
        />
      </main>
    </div>
  );
}

function LoginScreen({ onSignIn }) {
  const [email, setEmail] = useState("employee@acme.test");
  const [password, setPassword] = useState("demo123");
  const [error, setError] = useState("");

  async function submit(event) {
    event.preventDefault();
    try {
      await onSignIn(email, password);
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div className="login-shell">
      <section className="login-copy">
        <div className="eyebrow">Open-source service desk</div>
        <h1>Find the right person, while they can still help.</h1>
        <p>AIGenius routes every request by skill, capacity, shift, and leave, then explains the assignment.</p>
      </section>
      <section className="login-panel">
        <div className="card">
          <h2>Sign in to Acme</h2>
          <p className="muted">Demo password for every account: demo123</p>
          <form onSubmit={submit}>
            <label>Email</label>
            <input value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="username" />
            <label>Password</label>
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" />
            <div className="row" style={{ marginTop: 16 }}>
              <button className="btn" type="submit">Sign in</button>
            </div>
            {error ? <p className="error">{error}</p> : null}
          </form>
          <div className="demo-grid">
            {DEMO_ACCOUNTS.map(([label, demoEmail]) => (
              <button
                key={demoEmail}
                className="btn ghost"
                type="button"
                onClick={() => { setEmail(demoEmail); onSignIn(demoEmail, "demo123").catch((err) => setError(err.message)); }}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}

function Workspace({ view, ticketId, user, desks, onOpen, onError }) {
  if (view === "ticket") return <TicketDetail id={ticketId} user={user} onOpen={onOpen} onError={onError} />;
  if (view === "new") return <NewRequest desks={desks} onOpen={onOpen} />;
  if (view === "knowledge") return <Knowledge />;
  if (view === "notifications") return <Notifications />;
  if (view === "dashboard") return <Dashboard />;
  if (view === "coverage") return <Coverage />;
  if (view === "handover") return <Handover />;
  if (view === "analytics") return <Analytics />;
  if (view === "simulate") return <Simulate />;
  if (view === "admin") return <Admin />;
  if (view === "desks") return <Desks desks={desks} />;
  return <TicketList view={view} user={user} onOpen={onOpen} />;
}

function TicketList({ view, user, onOpen }) {
  const [tickets, setTickets] = useState([]);
  const query = user.role === "requester" ? "mine" : view === "home" ? "assigned" : view;
  const title = {
    home: "My requests", assigned: "My tickets", unassigned: "Unassigned",
    queue: user.role === "agent" ? "Team queue" : "All tickets", critical: "Critical",
  }[view] || "Tickets";

  useEffect(() => {
    api(`/api/tickets?view=${encodeURIComponent(query)}`).then(setTickets);
  }, [query]);

  return (
    <>
      <div className="topbar">
        <div>
          <h2>{title}</h2>
          <div className="muted">{tickets.length} tickets</div>
        </div>
        {user.role === "requester" ? <button className="btn" onClick={() => onOpen("new")}>New request</button> : null}
      </div>
      <div className="card">
        <table>
          <thead><tr><th>ID</th><th>Subject</th><th>Priority</th><th>Status</th><th>SLA</th></tr></thead>
          <tbody>
            {tickets.length ? tickets.map((ticket) => (
              <tr key={ticket.id} className="clickable" onClick={() => onOpen("ticket", ticket.id)}>
                <td>#{ticket.number || ""}</td>
                <td>{ticket.subject}</td>
                <td>{pill(ticket.priority)}</td>
                <td>{ticket.status}</td>
                <td>{slaLabel(ticket)}</td>
              </tr>
            )) : <tr><td colSpan={5} className="muted">No tickets in this view.</td></tr>}
          </tbody>
        </table>
      </div>
    </>
  );
}

function NewRequest({ desks, onOpen }) {
  const [deskId, setDeskId] = useState(desks[0]?.id || "");
  const [typeId, setTypeId] = useState(desks[0]?.request_types[0]?.id || "");
  const [subject, setSubject] = useState("");
  const [content, setContent] = useState("");
  const [values, setValues] = useState({});
  const [error, setError] = useState("");
  const desk = desks.find((item) => item.id === deskId) || desks[0];
  const type = desk?.request_types.find((item) => item.id === typeId) || desk?.request_types[0];

  useEffect(() => {
    if (desk && !desk.request_types.some((item) => item.id === typeId)) {
      setTypeId(desk.request_types[0]?.id || "");
      setValues({});
    }
  }, [deskId, desk, typeId]);

  async function submit(event) {
    event.preventDefault();
    const custom = {};
    (type?.fields || []).forEach((field) => {
      if (values[field.key]) custom[field.key] = values[field.key];
    });
    try {
      const ticket = await api("/api/tickets", {
        method: "POST",
        body: JSON.stringify({
          desk_id: deskId,
          request_type_id: typeId,
          subject,
          content,
          custom_fields: custom,
        }),
      });
      onOpen("ticket", ticket.id);
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <>
      <div className="topbar"><div><h2>New request</h2><div className="muted">Fields change with the request type.</div></div></div>
      <form className="card" onSubmit={submit}>
        <label>Service desk</label>
        <select value={deskId} onChange={(e) => setDeskId(e.target.value)}>
          {desks.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select>
        <label>Request type</label>
        <select value={typeId} onChange={(e) => { setTypeId(e.target.value); setValues({}); }}>
          {(desk?.request_types || []).map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select>
        <label>Title</label>
        <input value={subject} onChange={(e) => setSubject(e.target.value)} required />
        <label>Description</label>
        <textarea value={content} onChange={(e) => setContent(e.target.value)} required />
        {(type?.fields || []).map((field) => {
          const hidden = field.visible_when && String(values[field.visible_when.field] || "") !== String(field.visible_when.equals);
          if (hidden) return null;
          return (
            <div key={field.key} className="field">
              <label>{field.label}{field.required ? "" : " (optional)"}</label>
              {field.type === "select" ? (
                <select value={values[field.key] || ""} onChange={(e) => setValues({ ...values, [field.key]: e.target.value })} required={field.required}>
                  <option value="">Select</option>
                  {(field.options || []).map((option) => <option key={option}>{option}</option>)}
                </select>
              ) : (
                <input
                  type={field.type === "date" ? "date" : "text"}
                  value={values[field.key] || ""}
                  onChange={(e) => setValues({ ...values, [field.key]: e.target.value })}
                  required={field.required}
                />
              )}
            </div>
          );
        })}
        {error ? <p className="error">{error}</p> : null}
        <div className="row" style={{ marginTop: 16 }}>
          <button className="btn" type="submit">Submit request</button>
        </div>
      </form>
    </>
  );
}

function TicketDetail({ id, user, onOpen, onError }) {
  const [ticket, setTicket] = useState(null);
  const [agents, setAgents] = useState([]);
  const [assignee, setAssignee] = useState("");
  const [status, setStatus] = useState("in_progress");
  const [body, setBody] = useState("");
  const [visibility, setVisibility] = useState("public");
  const [draft, setDraft] = useState("");
  const [score, setScore] = useState(5);
  const staff = user.role !== "requester";

  async function reload() {
    const data = await api(`/api/tickets/${id}`);
    setTicket(data);
  }

  useEffect(() => {
    reload().catch((err) => onError(err.message));
    if (staff) {
      api("/api/admin/teams").then((data) => {
        setAgents(data.agents || []);
        setAssignee(data.agents?.[0]?.user_id || "");
      }).catch(() => {});
    }
  }, [id]);

  if (!ticket) return <p className="muted">Loading ticket…</p>;

  async function sendComment(event) {
    event.preventDefault();
    const updated = await api(`/api/tickets/${ticket.id}/comments`, {
      method: "POST",
      body: JSON.stringify({ body, visibility: staff ? visibility : "public" }),
    });
    setBody("");
    if (updated && updated.comments) setTicket(updated);
    else await reload();
  }

  async function upload(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    await api(`/api/tickets/${ticket.id}/attachments`, { method: "POST", body: form });
    await reload();
  }

  async function download(file) {
    const response = await fetch(`/api/attachments/${file.id}`, {
      headers: { Authorization: `Bearer ${getToken()}` },
    });
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = file.filename;
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <>
      <div className="topbar">
        <div>
          <div className="muted">#{ticket.number} · {ticket.category || ""} {ticket.subcategory || ""}</div>
          <h2>{ticket.subject}</h2>
        </div>
        <div>{pill(ticket.priority)} {pill(ticket.status)}</div>
      </div>
      <div className="layout-2">
        <div className="stack">
          <div className="card">
            <p>{ticket.content}</p>
            <div className="muted">Requester {ticket.requester_name || ""} · Owner {ticket.assignee_name || "Unassigned"}</div>
          </div>
          <div className="card">
            <h3>Conversation</h3>
            {(ticket.comments || []).length ? ticket.comments.map((comment) => (
              <div key={comment.id} className={`comment ${comment.visibility === "internal" ? "internal" : ""}`}>
                <strong>{comment.author_name}</strong> <span className="muted">{comment.visibility}</span>
                <p>{comment.body}</p>
              </div>
            )) : <p className="muted">No replies yet.</p>}
            <form onSubmit={sendComment}>
              <label>Reply</label>
              <textarea value={body} onChange={(e) => setBody(e.target.value)} required />
              {staff ? (
                <>
                  <label>Visibility</label>
                  <select value={visibility} onChange={(e) => setVisibility(e.target.value)}>
                    <option value="public">Public reply</option>
                    <option value="internal">Internal note</option>
                  </select>
                </>
              ) : null}
              <div className="row" style={{ marginTop: 12 }}>
                <button className="btn" type="submit">Send</button>
              </div>
            </form>
          </div>
        </div>
        <div className="stack">
          <div className="card">
            <h3>Assignment</h3>
            <p>{ticket.assignment_explanation || "Not assigned yet."}</p>
            <div className="muted">State: {ticket.assignment_state}</div>
            <div className="row" style={{ marginTop: 12 }}>
              {staff && ticket.assignment_state === "assigned" ? (
                <button className="btn" onClick={async () => { await api(`/api/tickets/${ticket.id}/accept`, { method: "POST" }); await reload(); }}>Accept</button>
              ) : null}
              {staff ? (
                <button className="btn secondary" onClick={async () => { await api(`/api/tickets/${ticket.id}/assign`, { method: "POST", body: JSON.stringify({}) }); await reload(); }}>Re-run assignment</button>
              ) : null}
            </div>
          </div>
          <div className="card">
            <h3>SLA</h3>
            <p>Response due {ticket.response_due_at || "—"}</p>
            <p>Resolution due {ticket.resolution_due_at || "—"}</p>
            {staff ? (
              <>
                <label>Move to</label>
                <select value={status} onChange={(e) => setStatus(e.target.value)}>
                  {["in_progress", "pending_customer", "pending_vendor", "pending_approval", "resolved", "closed"].map((item) => (
                    <option key={item}>{item}</option>
                  ))}
                </select>
                <button className="btn secondary" onClick={async () => {
                  await api(`/api/tickets/${ticket.id}/transition`, { method: "POST", body: JSON.stringify({ status, resolution_summary: "Updated from the workspace." }) });
                  await reload();
                }}>Update status</button>
              </>
            ) : null}
            {!staff && ticket.status === "resolved" ? (
              <>
                <button className="btn" onClick={async () => { await api(`/api/tickets/${ticket.id}/transition`, { method: "POST", body: JSON.stringify({ status: "closed" }) }); await reload(); }}>Close</button>
                <button className="btn secondary" onClick={async () => { await api(`/api/tickets/${ticket.id}/transition`, { method: "POST", body: JSON.stringify({ status: "reopened" }) }); await reload(); }}>Reopen</button>
                <label>Satisfaction</label>
                <select value={score} onChange={(e) => setScore(Number(e.target.value))}>
                  {[5, 4, 3, 2, 1].map((item) => <option key={item}>{item}</option>)}
                </select>
                <button className="btn ghost" onClick={async () => { await api(`/api/tickets/${ticket.id}/feedback`, { method: "POST", body: JSON.stringify({ score }) }); await reload(); }}>Send feedback</button>
              </>
            ) : null}
          </div>
          <div className="card">
            <h3>AI recommendation</h3>
            <p>{ticket.ai_recommendation ? ticket.ai_recommendation.reasoning : "No recommendation."}</p>
            {staff ? (
              <>
                <button className="btn ghost" onClick={async () => {
                  const result = await api("/api/knowledge/draft", { method: "POST", body: JSON.stringify({ query: `${ticket.subject} ${ticket.content}` }) });
                  setDraft(result.draft);
                }}>Draft reply from knowledge</button>
                {draft ? <p className="muted">{draft}</p> : null}
              </>
            ) : null}
          </div>
          <div className="card">
            <h3>Attachments</h3>
            {(ticket.attachments || []).map((file) => (
              <div key={file.id}>
                <button className="btn ghost" type="button" onClick={() => download(file)}>{file.filename}</button>
              </div>
            ))}
            <input type="file" onChange={upload} />
          </div>
          {staff ? (
            <div className="card">
              <h3>Manual assignment</h3>
              <select value={assignee} onChange={(e) => setAssignee(e.target.value)}>
                {agents.map((item) => <option key={item.user_id} value={item.user_id}>{item.name}</option>)}
              </select>
              <button className="btn secondary" onClick={async () => {
                await api(`/api/tickets/${ticket.id}/assign`, { method: "POST", body: JSON.stringify({ assignee_id: assignee, reason: "Manually assigned from the workspace." }) });
                await reload();
              }}>Assign</button>
            </div>
          ) : null}
          <div className="card">
            <h3>Activity</h3>
            {(ticket.activity || []).map((item) => <div key={item.id} className="muted">{item.action}</div>)}
          </div>
        </div>
      </div>
    </>
  );
}

function Knowledge() {
  const [query, setQuery] = useState("");
  const [rows, setRows] = useState([]);
  useEffect(() => {
    api(`/api/knowledge?q=${encodeURIComponent(query)}`).then(setRows);
  }, [query]);
  return (
    <>
      <div className="topbar"><h2>Knowledge</h2></div>
      <div className="card">
        <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search articles" />
        <div className="stack" style={{ marginTop: 12 }}>
          {rows.length ? rows.map((row) => (
            <div key={row.id}><strong>{row.title}</strong><p>{row.body}</p></div>
          )) : <p className="muted">No articles matched.</p>}
        </div>
      </div>
    </>
  );
}

function Notifications() {
  const [rows, setRows] = useState([]);
  useEffect(() => { api("/api/notifications").then(setRows); }, []);
  return (
    <>
      <div className="topbar"><h2>Notifications</h2></div>
      <div className="card stack">
        {rows.length ? rows.map((row) => (
          <div key={row.id}><strong>{row.title}</strong><p>{row.body}</p></div>
        )) : <p className="muted">No notifications.</p>}
      </div>
    </>
  );
}

function Dashboard() {
  const [data, setData] = useState(null);
  useEffect(() => { api("/api/manager/dashboard").then(setData); }, []);
  if (!data) return <p className="muted">Loading dashboard…</p>;
  return (
    <>
      <div className="topbar"><div><h2>Team operations</h2><div className="muted">Capacity, queues, and SLA pressure</div></div></div>
      <div className="stats">
        <div className="card stat"><span className="muted">Open</span><strong>{data.open_tickets}</strong></div>
        <div className="card stat"><span className="muted">Unassigned</span><strong>{data.unassigned}</strong></div>
        <div className="card stat"><span className="muted">Overdue</span><strong>{data.overdue}</strong></div>
        <div className="card stat"><span className="muted">Critical</span><strong>{data.critical}</strong></div>
      </div>
      <div className="card">
        <h3>Workload</h3>
        {data.workloads.map((row) => (
          <div key={row.user_id} style={{ margin: "12px 0" }}>
            <div className="row"><strong>{row.name}</strong><span className="muted">{row.on_pto ? "On PTO" : `${row.workload_percent}%`}</span></div>
            <div className="bar"><span style={{ width: `${row.on_pto ? 0 : Math.min(row.workload_percent, 100)}%` }} /></div>
          </div>
        ))}
      </div>
    </>
  );
}

function Coverage() {
  const [rows, setRows] = useState([]);
  useEffect(() => { api("/api/manager/skill-coverage").then(setRows); }, []);
  return (
    <>
      <div className="topbar"><h2>Skill coverage</h2></div>
      <div className="card">
        <table>
          <thead><tr><th>Skill</th><th>Experts</th><th>Available</th></tr></thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.skill}>
                <td>{row.skill}</td>
                <td>{row.experts.map((item) => item.name + (item.on_pto ? " (PTO)" : "")).join(", ")}</td>
                <td>{row.risk ? pill("high") : pill("ok")} {row.available_experts}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function Handover() {
  const [leaves, setLeaves] = useState([]);
  const [plans, setPlans] = useState({});
  useEffect(() => { api("/api/time-off").then(setLeaves); }, []);
  return (
    <>
      <div className="topbar"><h2>PTO handover</h2></div>
      <div className="stack">
        {leaves.map((leave) => (
          <div className="card" key={leave.id}>
            <div className="row">
              <strong>{leave.reason}</strong>
              <span className="muted">{leave.starts_at} → {leave.ends_at}</span>
              <button className="btn secondary" onClick={async () => {
                const plan = await api(`/api/time-off/${leave.id}/handover`);
                setPlans({ ...plans, [leave.id]: plan });
              }}>Review handover</button>
            </div>
            {plans[leave.id] ? (
              <>
                <p>{plans[leave.id].summary}</p>
                {plans[leave.id].tickets.map((ticket) => (
                  <p key={ticket.ticket_id}>#{ticket.number} {ticket.subject} → {ticket.recommended_owner || "fallback queue"}</p>
                ))}
                <button className="btn" onClick={async () => {
                  await api(`/api/time-off/${leave.id}/handover/approve`, { method: "POST" });
                  const next = await api("/api/time-off");
                  setLeaves(next);
                }}>Approve reassignment</button>
              </>
            ) : null}
          </div>
        ))}
      </div>
    </>
  );
}

function Analytics() {
  const [question, setQuestion] = useState("Which teams are overloaded?");
  const [answer, setAnswer] = useState("");
  return (
    <>
      <div className="topbar"><h2>Ask operations</h2></div>
      <div className="card">
        <input value={question} onChange={(e) => setQuestion(e.target.value)} />
        <button className="btn" onClick={async () => {
          const result = await api(`/api/manager/analytics?q=${encodeURIComponent(question)}`);
          setAnswer(result.answer);
        }}>Ask</button>
        <p>{answer}</p>
      </div>
    </>
  );
}

function Simulate() {
  const [data, setData] = useState(null);
  useEffect(() => { api("/api/assignment/simulate", { method: "POST" }).then(setData); }, []);
  if (!data) return <p className="muted">Simulating…</p>;
  return (
    <>
      <div className="topbar"><h2>Assignment simulation</h2></div>
      <div className="card">
        <table>
          <thead><tr><th>Ticket</th><th>Would assign</th><th>Why</th></tr></thead>
          <tbody>
            {data.results.map((row) => (
              <tr key={row.ticket_id}>
                <td>#{row.number} {row.subject}</td>
                <td>{row.simulated_assignee || "Escalate"}</td>
                <td>{row.explanation}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function Admin() {
  const [users, setUsers] = useState([]);
  const [teams, setTeams] = useState({ agents: [] });
  const [policies, setPolicies] = useState(null);
  useEffect(() => {
    api("/api/admin/users").then(setUsers);
    api("/api/admin/teams").then(setTeams);
    api("/api/admin/policies").then(setPolicies);
  }, []);
  if (!policies) return <p className="muted">Loading administration…</p>;
  return (
    <>
      <div className="topbar"><h2>Administration</h2></div>
      <div className="layout-2">
        <div className="card">
          <h3>People</h3>
          <table><tbody>{users.map((person) => <tr key={person.id}><td>{person.name}</td><td>{person.email}</td><td>{person.role}</td></tr>)}</tbody></table>
        </div>
        <div className="card">
          <h3>Agents</h3>
          {teams.agents.map((item) => (
            <p key={item.user_id}><strong>{item.name}</strong> · {item.on_pto ? "PTO" : `${item.workload_percent}%`} · {(item.skills || []).map((skill) => `${skill.name} ${skill.level}`).join(", ")}</p>
          ))}
        </div>
      </div>
      <div className="card" style={{ marginTop: 16 }}>
        <h3>Assignment policy</h3>
        <p className="muted">Skills {policies.assignment?.skill_weight}, capacity {policies.assignment?.capacity_weight}, fairness {policies.assignment?.fairness_weight}.</p>
        <h3>Workflows</h3>
        {(policies.workflows || []).map((rule) => <p key={rule.id}>{rule.name}</p>)}
      </div>
    </>
  );
}

function Desks({ desks }) {
  return (
    <>
      <div className="topbar"><h2>Service desks</h2></div>
      <div className="stack">
        {desks.map((desk) => (
          <div className="card" key={desk.id}>
            <h3>{desk.name}</h3>
            <p className="muted">{desk.description}</p>
            {desk.request_types.map((type) => (
              <div key={type.id}>{type.name} · {(type.fields || []).map((field) => field.label).join(", ")}</div>
            ))}
          </div>
        ))}
      </div>
    </>
  );
}
