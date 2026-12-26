#!/usr/bin/env bash
# Exercise every public backend URL with curl. Exit non-zero if any unexpected status appears.
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
INGEST_TOKEN="${EMAIL_INGEST_TOKEN:-dev-ingest-token}"
CRON_SECRET="${CRON_SECRET:-dev-cron-secret}"
PASSWORD="${DEMO_PASSWORD:-demo123}"
PASS=0
FAIL=0
REPORT="${REPORT_PATH:-/tmp/aigenius-curl-report.txt}"
: > "$REPORT"

log() {
  printf '%s\n' "$*" | tee -a "$REPORT"
}

expect() {
  local method="$1"
  local path="$2"
  local want="$3"
  shift 3
  local tmp
  tmp="$(mktemp)"
  local code
  code="$(curl -sS -o "$tmp" -w "%{http_code}" -X "$method" "${BASE_URL}${path}" "$@" || true)"
  local body
  body="$(tr '\n' ' ' < "$tmp" | cut -c1-220)"
  rm -f "$tmp"
  if [[ "$code" == "$want" || "$code" =~ ^($want)$ ]]; then
    PASS=$((PASS + 1))
    log "PASS $method $path -> $code"
  else
    FAIL=$((FAIL + 1))
    log "FAIL $method $path expected $want got $code body=$body"
  fi
}

json() {
  expect "$@" -H "Content-Type: application/json"
}

auth_json() {
  local method="$1"
  local path="$2"
  local want="$3"
  local token="$4"
  shift 4
  expect "$method" "$path" "$want" -H "Authorization: Bearer ${token}" -H "Content-Type: application/json" "$@"
}

STAMP="$(date +%s)"
log "=== AIGenius curl inventory against ${BASE_URL} ==="

expect GET /health 200
expect GET /api/health 200
expect GET / 200
expect GET /docs 200
expect GET /redoc 200
expect GET /openapi.json 200
expect GET /app 200
expect POST /test/metrics 200
expect GET /api/tickets 401
expect GET /sla/dashboard 200
expect GET /triage/stats "200|503"

json POST /api/auth/login 401 -d '{"email":"employee@acme.test","password":"wrong","organization":"acme"}'
json POST /api/auth/login 401 -d '{"email":"nobody@acme.test","password":"demo123","organization":"unknown-org"}'

LOGIN_BODY="$(mktemp)"
curl -sS -o "$LOGIN_BODY" -w "%{http_code}" -X POST "${BASE_URL}/api/auth/login" \
  -H "Content-Type: application/json" \
  -d "{\"email\":\"employee@acme.test\",\"password\":\"${PASSWORD}\",\"organization\":\"acme\"}" >/tmp/aigenius-login-code
EMPLOYEE="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["token"])' "$LOGIN_BODY")"
rm -f "$LOGIN_BODY"
AMIT="$(curl -sS -X POST "${BASE_URL}/api/auth/login" -H "Content-Type: application/json" \
  -d "{\"email\":\"amit@acme.test\",\"password\":\"${PASSWORD}\",\"organization\":\"acme\"}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')"
MANAGER="$(curl -sS -X POST "${BASE_URL}/api/auth/login" -H "Content-Type: application/json" \
  -d "{\"email\":\"manager@acme.test\",\"password\":\"${PASSWORD}\",\"organization\":\"acme\"}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')"
ADMIN="$(curl -sS -X POST "${BASE_URL}/api/auth/login" -H "Content-Type: application/json" \
  -d "{\"email\":\"admin@acme.test\",\"password\":\"${PASSWORD}\",\"organization\":\"acme\"}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')"
log "PASS POST /api/auth/login (employee, amit, manager, admin)"
PASS=$((PASS + 4))

auth_json GET /api/auth/me 200 "$EMPLOYEE"
auth_json GET /api/desks 200 "$EMPLOYEE"
auth_json GET /api/tickets 200 "$EMPLOYEE"
auth_json GET "/api/tickets?view=mine" 200 "$EMPLOYEE"
auth_json GET "/api/tickets?view=assigned" 200 "$AMIT"
auth_json GET "/api/tickets?view=unassigned" 200 "$AMIT"
auth_json GET "/api/tickets?view=queue" 200 "$AMIT"
auth_json GET "/api/tickets?view=critical" 200 "$AMIT"
auth_json GET /api/notifications 200 "$EMPLOYEE"
auth_json GET /api/knowledge 200 "$EMPLOYEE"
auth_json GET "/api/knowledge?q=vpn" 200 "$EMPLOYEE"
auth_json GET "/api/triage/preview?subject=vpn&content=cannot%20connect" 200 "$EMPLOYEE"
auth_json GET /api/time-off 200 "$EMPLOYEE"
auth_json GET /api/manager/dashboard 403 "$EMPLOYEE"
auth_json GET /api/manager/dashboard 200 "$MANAGER"
auth_json GET /api/manager/skill-coverage 200 "$MANAGER"
auth_json GET "/api/manager/analytics?q=Who%20can%20handle%20database%20tickets" 200 "$MANAGER"
auth_json POST /api/assignment/simulate 200 "$MANAGER"
auth_json GET /api/admin/users 200 "$ADMIN"
auth_json GET /api/admin/teams 200 "$ADMIN"
auth_json GET /api/admin/policies 200 "$ADMIN"

DESK_JSON="$(curl -sS "${BASE_URL}/api/desks" -H "Authorization: Bearer ${EMPLOYEE}")"
IDS="$(python3 -c '
import json,sys
desks=json.loads(sys.argv[1])
it=next(d for d in desks if d["slug"]=="it")
db=next(t for t in it["request_types"] if t["name"]=="Database incident")
laptop=next(t for t in it["request_types"] if t["name"]=="Laptop issues")
print(it["id"], db["id"], laptop["id"])
' "$DESK_JSON")"
DESK_ID="$(echo "$IDS" | awk '{print $1}')"
DB_TYPE="$(echo "$IDS" | awk '{print $2}')"
LAPTOP_TYPE="$(echo "$IDS" | awk '{print $3}')"

TICKET="$(curl -sS -X POST "${BASE_URL}/api/tickets" \
  -H "Authorization: Bearer ${EMPLOYEE}" -H "Content-Type: application/json" \
  -d "{\"desk_id\":\"${DESK_ID}\",\"request_type_id\":\"${DB_TYPE}\",\"subject\":\"Production database latency\",\"content\":\"Our production database is experiencing high latency, and customers are unable to complete payments.\",\"custom_fields\":{\"system\":\"payments-db\",\"environment\":\"production\"}}")"
TICKET_ID="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["id"])' "$TICKET")"
TICKET_NUMBER="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["number"])' "$TICKET")"
log "PASS POST /api/tickets -> ${TICKET_NUMBER} ${TICKET_ID}"
PASS=$((PASS + 1))

auth_json GET "/api/tickets/${TICKET_ID}" 200 "$AMIT"
auth_json POST "/api/tickets/${TICKET_ID}/accept" 200 "$AMIT"
auth_json POST "/api/tickets/${TICKET_ID}/comments" 200 "$AMIT" \
  -d '{"body":"Investigating now.","visibility":"public"}'
auth_json POST "/api/tickets/${TICKET_ID}/comments" 200 "$AMIT" \
  -d '{"body":"Checking slow query log.","visibility":"internal"}'
auth_json POST "/api/tickets/${TICKET_ID}/assign" 200 "$MANAGER" \
  -d '{"reason":"curl inventory reassignment"}'
auth_json POST "/api/knowledge/draft" 200 "$AMIT" \
  -d '{"query":"vpn cannot connect"}'

UPLOAD_CODE="$(curl -sS -o /tmp/aigenius-upload.json -w "%{http_code}" -X POST \
  "${BASE_URL}/api/tickets/${TICKET_ID}/attachments" \
  -H "Authorization: Bearer ${EMPLOYEE}" \
  -F "file=@/etc/hosts;type=text/plain;filename=notes.txt")"
if [[ "$UPLOAD_CODE" == "200" ]]; then
  PASS=$((PASS + 1))
  log "PASS POST /api/tickets/{id}/attachments -> 200"
  ATTACH_ID="$(python3 -c 'import json; print(json.load(open("/tmp/aigenius-upload.json"))["id"])')"
  expect GET "/api/attachments/${ATTACH_ID}" 200 -H "Authorization: Bearer ${EMPLOYEE}"
else
  FAIL=$((FAIL + 1))
  log "FAIL POST /api/tickets/{id}/attachments got ${UPLOAD_CODE}"
fi

expect POST "/api/tickets/${TICKET_ID}/attachments" 400 \
  -H "Authorization: Bearer ${EMPLOYEE}" \
  -F "file=@/etc/hosts;type=application/octet-stream;filename=payload.exe"

auth_json POST "/api/tickets/${TICKET_ID}/transition" 200 "$AMIT" \
  -d '{"status":"resolved","resolution_summary":"Killed the blocking query."}'
auth_json POST "/api/tickets/${TICKET_ID}/feedback" 200 "$EMPLOYEE" \
  -d '{"score":5}'
auth_json POST "/api/tickets/${TICKET_ID}/transition" 200 "$EMPLOYEE" \
  -d '{"status":"closed"}'

json POST /sla/tickets 200 -d "{\"tickets\":[{\"id\":\"CURL-SLA-${STAMP}\",\"priority\":\"high\",\"customer_tier\":\"enterprise\",\"status\":\"open\",\"subject\":\"CASB Salesforce sync not working\",\"content\":\"Our CASB integration with Salesforce has stopped syncing.\",\"created_at\":\"2026-12-26T10:00:00Z\",\"updated_at\":\"2026-12-26T10:00:00Z\"}]}"
expect GET /sla/dashboard 200
expect GET "/sla/tickets/CURL-SLA-${STAMP}" 200
expect GET /api/sla/dashboard 200
json POST /triage/classify "200|503" -d '{"ticket_id":"TICKET-001","subject":"CASB Salesforce sync issue","content":"Our CASB integration with Salesforce has stopped syncing data since yesterday."}'
json POST /triage/respond "200|503" -d '{"ticket_id":"TICKET-001","query":"How do I configure CASB for Salesforce integration?"}'
json POST /triage/ingest "200|501|503" -d '{"url":"https://example.com/docs","max_pages":1}'
expect GET /triage/stats "200|503"
expect GET /api/triage/stats "200|503"

expect POST /api/integrations/email 401 -H "Content-Type: application/json" \
  -d '{"from_email":"employee@acme.test","subject":"VPN help","body":"Please help me configure VPN."}'
expect POST /api/integrations/email 200 \
  -H "Content-Type: application/json" -H "X-Ingest-Token: ${INGEST_TOKEN}" \
  -d '{"from_email":"employee@acme.test","subject":"VPN will not connect","body":"I cannot connect to the company VPN from my MacBook.","organization":"acme","desk_slug":"it"}'

expect POST /api/internal/assignment-sweep 401
expect POST /api/internal/assignment-sweep 200 -H "X-Cron-Secret: ${CRON_SECRET}"
expect GET /api/internal/sla-sweep 200 -H "Authorization: Bearer ${CRON_SECRET}"
expect POST /api/internal/sla-sweep 200 -H "X-Cron-Secret: ${CRON_SECRET}"

auth_json POST /api/admin/desks 200 "$ADMIN" -d "{\"name\":\"Lab desk\",\"slug\":\"lab-desk-${STAMP}\",\"description\":\"Created by curl inventory\"}"
auth_json POST /api/knowledge 200 "$ADMIN" -d '{"title":"Reset VPN","body":"Restart the client and reconnect.","tags":["vpn"]}'
auth_json POST /api/time-off 200 "$AMIT" -d "{\"starts_at\":\"2027-01-01T00:00:00Z\",\"ends_at\":\"2027-01-05T00:00:00Z\",\"reason\":\"curl-test\"}"

NOTIF="$(curl -sS "${BASE_URL}/api/notifications" -H "Authorization: Bearer ${EMPLOYEE}")"
NOTIF_ID="$(python3 -c 'import json,sys; rows=json.loads(sys.argv[1]); print(rows[0]["id"] if rows else "")' "$NOTIF")"
if [[ -n "$NOTIF_ID" ]]; then
  auth_json POST "/api/notifications/${NOTIF_ID}/read" 200 "$EMPLOYEE"
else
  log "SKIP POST /api/notifications/{id}/read (none)"
fi

LEAVE="$(curl -sS "${BASE_URL}/api/time-off" -H "Authorization: Bearer ${MANAGER}")"
LEAVE_ID="$(python3 -c 'import json,sys; rows=json.loads(sys.argv[1]); print(rows[0]["id"] if rows else "")' "$LEAVE")"
if [[ -n "$LEAVE_ID" ]]; then
  auth_json GET "/api/time-off/${LEAVE_ID}/handover" 200 "$MANAGER"
  auth_json POST "/api/time-off/${LEAVE_ID}/handover/approve" 200 "$MANAGER"
else
  log "SKIP time-off handover (none)"
fi

auth_json POST /api/auth/logout 200 "$EMPLOYEE"

log "=== ${PASS} passed, ${FAIL} failed ==="
if [[ "$FAIL" -ne 0 ]]; then
  exit 1
fi
