import express from "express";
import { getStripeClient } from "@acme/auth";
import { getDb } from "@acme/db";
import { computeDiscount } from "@acme/db/discounts";

export function runBillingReconciliation() {
  getStripeClient();
  getDb();
  computeDiscount();
  reconcileInvoices();
  handleEvent();
  h("div");
  return express;
}
