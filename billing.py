"""Creem billing: checkout sessions and subscription webhooks.

Creem is the merchant of record (it collects and remits global tax), so this
module stays thin: create a checkout session carrying our org id and plan in
metadata, then let signed webhooks drive the workspace store. The workspace
plan is the entitlement source of truth -- see workspace.PLAN_LIMITS -- and
webhook application is idempotent per Creem event id, because Creem retries
deliveries.

Configuration (environment):
  CREEM_API_KEY             API key (test key with test-api.creem.io base)
  CREEM_WEBHOOK_SECRET      signing secret for webhook verification
  CREEM_PRODUCT_STARTER     product id for the Starter plan
  CREEM_PRODUCT_PROFESSIONAL product id for the Professional plan
  CREEM_TEST_MODE=1         use the sandbox API base
Without them, checkout creation reports not-configured instead of failing
the request path; the rest of the product keeps working.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import uuid
from typing import Any, Callable, Optional

PLANS = ("starter", "professional", "enterprise")
_ACTIVE_EVENTS = {"checkout.completed", "subscription.paid", "subscription.active", "subscription.trialing"}


class BillingNotConfigured(RuntimeError):
    pass


class BillingError(RuntimeError):
    pass


def _api_base() -> str:
    if os.getenv("CREEM_TEST_MODE") == "1":
        return "https://test-api.creem.io"
    return (os.getenv("CREEM_API_BASE") or "https://api.creem.io").rstrip("/")


def product_id_for(plan: str) -> Optional[str]:
    return os.getenv(f"CREEM_PRODUCT_{plan.upper()}") or None


def plan_for_product(product_id: Optional[str]) -> Optional[str]:
    if not product_id:
        return None
    for plan in PLANS:
        if product_id_for(plan) == product_id:
            return plan
    return None


def billing_enabled() -> bool:
    return bool(os.getenv("CREEM_API_KEY")) and any(product_id_for(p) for p in PLANS)


def create_checkout(
    *,
    plan: str,
    org_id: str,
    email: str,
    success_url: str,
    _post: Optional[Callable[..., Any]] = None,
) -> dict:
    """Create a Creem checkout session and return the checkout entity."""
    api_key = os.getenv("CREEM_API_KEY")
    product_id = product_id_for(plan)
    if not api_key or not product_id:
        raise BillingNotConfigured(
            "Billing is not configured yet (missing CREEM_API_KEY or product ids).")
    payload = {
        "product_id": product_id,
        "request_id": f"{org_id}-{plan}-{uuid.uuid4().hex[:8]}",
        "success_url": success_url,
        "customer": {"email": email},
        "metadata": {"org_id": org_id, "plan": plan},
    }
    poster = _post
    if poster is None:
        import requests

        def poster(url, json, headers, timeout=30):  # noqa: ANN202 - thin wrapper
            response = requests.post(url, json=json, headers=headers, timeout=timeout)
            try:
                body = response.json()
            except ValueError:
                body = {}
            return response.status_code, body

    status, body = poster(
        f"{_api_base()}/v1/checkouts",
        json=payload,
        headers={"x-api-key": api_key, "Content-Type": "application/json"},
    )
    if status != 200 or not isinstance(body, dict) or not body.get("checkout_url"):
        raise BillingError(f"Creem checkout failed ({status})")
    return body


def verify_webhook_signature(raw_body: bytes, signature: Optional[str], secret: Optional[str] = None) -> bool:
    """Creem signs the raw body with HMAC-SHA256 hex under the webhook secret."""
    secret = secret if secret is not None else os.getenv("CREEM_WEBHOOK_SECRET")
    if not secret or not signature:
        return False
    expected = hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature.strip())


def _metadata_of(obj: dict) -> dict:
    meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
    subscription = obj.get("subscription") if isinstance(obj.get("subscription"), dict) else {}
    sub_meta = subscription.get("metadata") if isinstance(subscription.get("metadata"), dict) else {}
    return {**sub_meta, **meta}


def apply_event(payload: dict) -> dict:
    """Apply one verified Creem webhook event to the workspace store."""
    import workspace

    event_type = str(payload.get("eventType") or "")
    obj = payload.get("object") if isinstance(payload.get("object"), dict) else {}
    metadata = _metadata_of(obj)
    org_id = metadata.get("org_id")
    subscription = obj.get("subscription") if isinstance(obj.get("subscription"), dict) else (
        obj if obj.get("object") == "subscription" else {})
    customer = obj.get("customer") if isinstance(obj.get("customer"), dict) else subscription.get("customer")
    if not org_id and isinstance(customer, dict) and customer.get("email"):
        org_id = workspace.org_id_for_email(str(customer["email"]))
    if not org_id:
        return {"applied": False, "reason": "no org_id in metadata or customer email"}

    product = subscription.get("product") if isinstance(subscription.get("product"), dict) else obj.get("product")
    product_id = (product or {}).get("id") if isinstance(product, dict) else product
    plan = metadata.get("plan") or plan_for_product(product_id)
    period_end = subscription.get("current_period_end_date")
    event_id = payload.get("id")

    if event_type in _ACTIVE_EVENTS:
        if plan not in PLANS:
            return {"applied": False, "reason": f"no plan for event {event_type}"}
        org = workspace.set_org_billing(
            org_id, plan=plan, trial_ends=period_end,
            subscription_id=subscription.get("id"),
            customer_id=(customer or {}).get("id"),
            billing_status="active", event_id=event_id)
    elif event_type == "subscription.scheduled_cancel":
        org = workspace.set_org_billing(
            org_id, trial_ends=period_end, billing_status="scheduled_cancel", event_id=event_id)
    elif event_type in ("subscription.canceled", "subscription.expired", "subscription.unpaid",
                        "subscription.paused", "refund.created"):
        org = workspace.set_org_billing(
            org_id, plan="trial", trial_ends=period_end, billing_status="inactive", event_id=event_id)
    elif event_type == "subscription.past_due":
        org = workspace.set_org_billing(org_id, billing_status="past_due", event_id=event_id)
    else:
        return {"applied": False, "reason": f"unhandled event {event_type}"}

    if org is None:
        return {"applied": False, "reason": "unknown org"}
    return {"applied": True, "org_id": org_id, "plan": org.get("plan")}
