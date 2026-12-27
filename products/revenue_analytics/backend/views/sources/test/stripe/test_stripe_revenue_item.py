import csv
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any

from posthog.test.base import APIBaseTest, ClickhouseTestMixin, snapshot_clickhouse_queries

from parameterized import parameterized

from posthog.schema import CurrencyCode, HogQLQueryModifiers

from posthog.hogql import ast
from posthog.hogql.query import execute_hogql_query

from products.revenue_analytics.backend.views.schemas.revenue_item import SCHEMA as REVENUE_ITEM_SCHEMA
from products.revenue_analytics.backend.views.sources.stripe.revenue_item import (
    _calculate_months_for_period as calculate_months_for_period,
    build,
)
from products.revenue_analytics.backend.views.sources.test.stripe.base import StripeSourceBaseTest
from products.warehouse_sources.backend.facade.models import ExternalDataSchema
from products.warehouse_sources.backend.facade.sources import (
    CHARGE_RESOURCE_NAME,
    CUSTOMER_RESOURCE_NAME,
    INVOICE_PAYMENT_RESOURCE_NAME,
    INVOICE_RESOURCE_NAME,
    PRODUCT_RESOURCE_NAME,
    SUBSCRIPTION_RESOURCE_NAME,
)
from products.warehouse_sources.backend.facade.testing import create_data_warehouse_table_from_csv


class TestRevenueItemStripeBuilder(StripeSourceBaseTest):
    def setUp(self):
        super().setUp()
        self.setup_stripe_external_data_source()

    def test_build_revenue_item_query_with_all_schemas(self):
        """Test building revenue item query when all required schemas exist."""
        # Setup with all relevant schemas for revenue items
        schemas = [
            CHARGE_RESOURCE_NAME,
            CUSTOMER_RESOURCE_NAME,
            INVOICE_RESOURCE_NAME,
            PRODUCT_RESOURCE_NAME,
            SUBSCRIPTION_RESOURCE_NAME,
        ]
        self.setup_stripe_external_data_source(schemas=schemas)
        revenue_table = self.get_stripe_table_by_schema_name(INVOICE_RESOURCE_NAME)

        query = build(self.stripe_handle)

        # Test the query structure
        self.assertQueryContainsFields(query.query, REVENUE_ITEM_SCHEMA)
        self.assertBuiltQueryStructure(query, str(revenue_table.id), f"stripe.{self.external_data_source.prefix}")

        # Print and snapshot the generated HogQL query
        query_sql = query.query.to_hogql()
        self.assertQueryMatchesSnapshot(query_sql, replace_all_numbers=True)

    def test_build_revenue_item_query_with_minimal_schemas(self):
        """Test building revenue item query with minimal required schemas."""
        # Setup with minimal schemas that might be required
        schemas = [INVOICE_RESOURCE_NAME]
        self.setup_stripe_external_data_source(schemas=schemas)

        query = build(self.stripe_handle)

        # Print and snapshot for minimal case
        query_sql = query.query.to_hogql()
        self.assertQueryMatchesSnapshot(query_sql, replace_all_numbers=True)

    def test_build_with_subscription_schemas_only(self):
        """Test building revenue item query with subscription-related schemas only."""
        # Setup with subscription schemas
        schemas = [
            SUBSCRIPTION_RESOURCE_NAME,
            PRODUCT_RESOURCE_NAME,
        ]
        self.setup_stripe_external_data_source(schemas=schemas)

        # Print and snapshot for subscription case
        query = build(self.stripe_handle)
        query_sql = query.query.to_hogql()
        self.assertQueryMatchesSnapshot(query_sql, replace_all_numbers=True)

    def test_build_with_no_relevant_schemas(self):
        """Test that build returns view even when no relevant schemas exist."""
        # Setup without any relevant schemas
        self.setup_stripe_external_data_source(schemas=[])

        query = build(self.stripe_handle)

        self.assertQueryContainsFields(query.query, REVENUE_ITEM_SCHEMA)
        self.assertBuiltQueryStructure(
            query,
            str(self.stripe_handle.source.id),  # type: ignore
            f"stripe.{self.external_data_source.prefix}",
            expected_test_comments="no_schema",
        )
        # Print and snapshot the generated HogQL query
        self.assertQueryMatchesSnapshot(query.query.to_hogql(), replace_all_numbers=True)

    def test_build_with_no_source(self):
        """Test that build returns none when source is None."""
        handle = self.create_stripe_handle_without_source()

        with self.assertRaises(ValueError):
            build(handle)

    def test_revenue_item_query_contains_required_fields(self):
        """Test that the generated query contains all required revenue item fields."""
        # Setup with comprehensive schemas
        schemas = [
            CHARGE_RESOURCE_NAME,
            CUSTOMER_RESOURCE_NAME,
            INVOICE_RESOURCE_NAME,
            PRODUCT_RESOURCE_NAME,
        ]
        self.setup_stripe_external_data_source(schemas=schemas)

        query = build(self.stripe_handle)
        query_sql = query.query.to_hogql()

        # Check for specific fields in the query based on the revenue item schema
        self.assertIn("id", query_sql)
        self.assertIn("source_label", query_sql)

        # Check that source_label contains the expected prefix
        expected_prefix = f"stripe.{self.external_data_source.prefix}"
        self.assertIn(f"'{expected_prefix}'", query_sql)

    def test_revenue_item_query_with_currency_conversion(self):
        """Test revenue item query includes currency conversion logic."""
        # Set team base currency to test conversion
        self.set_team_base_currency("EUR")

        schemas = [CHARGE_RESOURCE_NAME, INVOICE_RESOURCE_NAME]
        self.setup_stripe_external_data_source(schemas=schemas)

        query = build(self.stripe_handle)
        query_sql = query.query.to_hogql()

        # Check for currency-related fields/functions
        # The specific implementation may vary
        self.assertIn("currency", query_sql.lower())

        # Print and snapshot for currency conversion case
        self.assertQueryMatchesSnapshot(query_sql, replace_all_numbers=True)

    def test_build_revenue_item_query_excludes_invoice_payment_charges(self):
        schemas = [CHARGE_RESOURCE_NAME, INVOICE_RESOURCE_NAME, INVOICE_PAYMENT_RESOURCE_NAME]
        self.setup_stripe_external_data_source(schemas=schemas)

        query_sql = build(self.stripe_handle).query.to_hogql()

        self.assertIn("invoice_id", query_sql)
        self.assertIn("payment_intent", query_sql)
        self.assertQueryMatchesSnapshot(query_sql, replace_all_numbers=True)

    @parameterized.expand(
        [
            # Same month
            ("2021-01-01", "2021-01-07", 1),
            ("2021-01-01", "2021-01-31", 1),
            # Adjacent months but still 1-month period
            ("2021-01-01", "2021-02-01", 1),
            ("2021-01-15", "2021-02-15", 1),
            # Multi-month periods
            ("2021-01-01", "2021-03-31", 3),
            ("2021-01-01", "2021-06-30", 6),
            ("2021-01-01", "2021-12-31", 12),
            # Cross-year periods
            ("2021-12-01", "2022-01-31", 2),
            ("2021-01-01", "2022-12-31", 24),
            # Edge cases - partial months
            ("2021-01-15", "2021-01-31", 1),
            ("2021-01-01", "2021-01-15", 1),
            ("2021-01-25", "2021-02-10", 1),
            # Leap year
            ("2020-02-01", "2020-02-29", 1),
            ("2020-01-01", "2020-12-31", 12),
            # Ever-increasing periods on limit
            ("2021-01-01", "2021-02-01", 1),
            ("2021-01-01", "2021-02-05", 1),
            ("2021-01-01", "2021-02-10", 1),
            ("2021-01-01", "2021-02-14", 1),
            ("2021-01-01", "2021-02-15", 1),
            ("2021-01-01", "2021-02-16", 2),
            ("2021-01-01", "2021-02-17", 2),
            ("2021-01-01", "2021-02-20", 2),
            ("2021-01-01", "2021-02-25", 2),
            ("2021-01-01", "2021-02-28", 2),
        ]
    )
    def test_calculate_months_for_period_parameterized(self, start_date, end_date, expected_months):
        response: list[list[Any]] = execute_hogql_query(
            ast.SelectQuery(
                select=[
                    calculate_months_for_period(
                        start_timestamp=ast.Call(name="toDateTime", args=[ast.Constant(value=start_date)]),
                        end_timestamp=ast.Call(name="toDateTime", args=[ast.Constant(value=end_date)]),
                    )
                ]
            ),
            self.team,
        ).results

        assert response[0][0] == expected_months

    @snapshot_clickhouse_queries
    def test_calculate_months_query_snapshot(self):
        response: list[list[Any]] = execute_hogql_query(
            ast.SelectQuery(
                select=[
                    calculate_months_for_period(
                        start_timestamp=ast.Call(name="toDateTime", args=[ast.Constant(value="2021-01-01")]),
                        end_timestamp=ast.Call(name="toDateTime", args=[ast.Constant(value="2021-01-07")]),
                    )
                ]
            ),
            self.team,
        ).results

        assert response[0][0] == 1


def _nullable_columns(basic_types: dict[str, str]) -> dict[str, dict[str, str | bool]]:
    from products.warehouse_sources.backend.facade.hogql import CLICKHOUSE_HOGQL_MAPPING, clean_type

    return {
        key: {
            "hogql": CLICKHOUSE_HOGQL_MAPPING[clean_type(value)].__name__,
            "clickhouse": f"Nullable({value})",
            "valid": True,
        }
        for key, value in basic_types.items()
    }


def _invoice_lines(item_id: str, amount: int) -> str:
    return (
        '{"data":[{'
        f'"id":"{item_id}","amount":{amount},"currency":"usd",'
        '"discount_amounts":[],"price":{"product":"prod_1"},'
        '"period":{"start":1735689600,"end":1735689600}'
        "}]}"
    )


INVOICE_COLUMNS = _nullable_columns(
    {
        "id": "String",
        "paid": "UInt8",
        "lines": "String",
        "created": "Int64",
        "currency": "String",
        "customer": "String",
        "subscription": "String",
        "discount": "String",
        "status": "String",
    }
)
CHARGE_COLUMNS = _nullable_columns(
    {
        "id": "String",
        "status": "String",
        "created": "Int64",
        "invoice": "String",
        "currency": "String",
        "customer": "String",
        "payment_intent": "String",
        "amount_captured": "Int64",
    }
)
INVOICE_PAYMENT_COLUMNS = _nullable_columns(
    {
        "id": "String",
        "invoice": "String",
        "payment": "String",
        "status": "String",
    }
)

INVOICE_TEST_BUCKET = "test_storage_bucket-posthog.revenue_analytics.revenue_item.stripe_invoices"
CHARGE_TEST_BUCKET = "test_storage_bucket-posthog.revenue_analytics.revenue_item.stripe_charges"
INVOICE_PAYMENT_TEST_BUCKET = "test_storage_bucket-posthog.revenue_analytics.revenue_item.stripe_invoice_payments"


class TestStripeRevenueItemInvoicelessCharges(ClickhouseTestMixin, APIBaseTest):
    def setUp(self):
        super().setUp()
        self.team.base_currency = CurrencyCode.USD.value
        self.team.save()

        self.invoice_csv = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="")
        csv.writer(self.invoice_csv).writerows(
            [
                ["id", "paid", "lines", "created", "currency", "customer", "subscription", "discount", "status"],
                [
                    "in_legacy",
                    1,
                    _invoice_lines("il_legacy", 3000),
                    1735689600,
                    "usd",
                    "cus_legacy",
                    "sub_legacy",
                    "",
                    "paid",
                ],
                [
                    "in_basil",
                    1,
                    _invoice_lines("il_basil", 12000),
                    1735689600,
                    "usd",
                    "cus_basil",
                    "sub_basil",
                    "",
                    "paid",
                ],
                ["in_charge", 1, _invoice_lines("il_charge", 4000), 1735689600, "usd", "cus_charge", "", "", "paid"],
            ]
        )
        self.invoice_csv.close()

        self.charge_csv = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="")
        csv.writer(self.charge_csv).writerows(
            [
                ["id", "status", "created", "invoice", "currency", "customer", "payment_intent", "amount_captured"],
                ["ch_legacy", "succeeded", 1735689600, "in_legacy", "usd", "cus_legacy", "pi_legacy", 3000],
                ["ch_basil", "succeeded", 1735689600, "", "usd", "cus_basil", "pi_basil", 12000],
                ["ch_direct", "succeeded", 1735689600, "", "usd", "cus_charge", "", 4000],
                ["ch_oneoff", "succeeded", 1735689600, "", "usd", "cus_oneoff", "pi_oneoff", 5000],
            ]
        )
        self.charge_csv.close()

        self.invoice_payment_csv = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="")
        csv.writer(self.invoice_payment_csv).writerows(
            [
                ["id", "invoice", "payment", "status"],
                ["inpay_legacy", "in_legacy", '{"type":"payment_intent","payment_intent":"pi_legacy"}', "paid"],
                ["inpay_basil", "in_basil", '{"type":"payment_intent","payment_intent":"pi_basil"}', "paid"],
                ["inpay_charge", "in_charge", '{"type":"charge","charge":"ch_direct"}', "paid"],
            ]
        )
        self.invoice_payment_csv.close()

        self.invoices_table, self.source, self.credential, _, self.invoices_cleanup = (
            create_data_warehouse_table_from_csv(
                Path(self.invoice_csv.name),
                "stripe_invoice",
                INVOICE_COLUMNS,
                INVOICE_TEST_BUCKET,
                self.team,
            )
        )
        self.charges_table, _, _, _, self.charges_cleanup = create_data_warehouse_table_from_csv(
            Path(self.charge_csv.name),
            "stripe_charge",
            CHARGE_COLUMNS,
            CHARGE_TEST_BUCKET,
            self.team,
            source=self.source,
            credential=self.credential,
        )
        self.invoice_payments_table, _, _, _, self.invoice_payments_cleanup = create_data_warehouse_table_from_csv(
            Path(self.invoice_payment_csv.name),
            "stripe_invoicepayment",
            INVOICE_PAYMENT_COLUMNS,
            INVOICE_PAYMENT_TEST_BUCKET,
            self.team,
            source=self.source,
            credential=self.credential,
        )

        for name, table in [
            (INVOICE_RESOURCE_NAME, self.invoices_table),
            (CHARGE_RESOURCE_NAME, self.charges_table),
            (INVOICE_PAYMENT_RESOURCE_NAME, self.invoice_payments_table),
        ]:
            ExternalDataSchema.objects.create(
                team=self.team,
                name=name,
                source=self.source,
                table=table,
                should_sync=True,
                last_synced_at="2024-01-01",
            )

    def tearDown(self):
        self.invoices_cleanup()
        self.charges_cleanup()
        self.invoice_payments_cleanup()
        for csv_file in [self.invoice_csv, self.charge_csv, self.invoice_payment_csv]:
            Path(csv_file.name).unlink(missing_ok=True)
        super().tearDown()

    def _revenue_items(self) -> list[tuple[Any, ...]]:
        response = execute_hogql_query(
            query=ast.SelectQuery(
                select=[
                    ast.Field(chain=["id"]),
                    ast.Field(chain=["invoice_id"]),
                    ast.Field(chain=["amount"]),
                ],
                select_from=ast.JoinExpr(
                    table=ast.Field(chain=[f"stripe.posthog_test.{REVENUE_ITEM_SCHEMA.source_suffix}"])
                ),
                order_by=[ast.OrderExpr(expr=ast.Field(chain=["id"]))],
            ),
            team=self.team,
            modifiers=HogQLQueryModifiers(formatCsvAllowDoubleQuotes=True),
        )
        return response.results

    def test_counts_invoice_payments_once_and_keeps_invoiceless_charges(self):
        rows = self._revenue_items()
        ids = [row[0] for row in rows]
        total = sum((row[2] for row in rows), Decimal("0"))

        self.assertEqual(ids, ["ch_oneoff", "il_basil", "il_charge", "il_legacy"])
        self.assertEqual(total, Decimal("240"))
        self.assertNotIn("ch_legacy", ids)
        self.assertNotIn("ch_basil", ids)
        self.assertNotIn("ch_direct", ids)

    def test_legacy_invoice_id_still_excludes_charges_without_invoice_payment(self):
        ExternalDataSchema.objects.filter(source=self.source, name=INVOICE_PAYMENT_RESOURCE_NAME).delete()

        rows = self._revenue_items()
        ids = [row[0] for row in rows]

        self.assertIn("il_legacy", ids)
        self.assertIn("ch_oneoff", ids)
        self.assertNotIn("ch_legacy", ids)
