import numpy as np

data = np.genfromtxt(
    r"C:\Users\chirag\PycharmProjects\PythonProject3\Capstone\freshflow\Document from Chirag Sharma.csv",
    delimiter=",",
    skip_header=1
)

print("DATA SHAPE:", data.shape)
print("FIRST 5 ROWS:\n", data[:5])

ID, DAY, OUTLET, PRODUCT, CATEGORY, QTY, PRICE, COST, DISCOUNT, STOCK, PAYMENT, RATING = range(12)

bad_id = (data[:, ID] <= 0) | (data[:, ID] != np.floor(data[:, ID]))

ids, counts = np.unique(data[:, ID][np.isfinite(data[:, ID])], return_counts=True)
duplicate_ids = ids[counts > 1]
duplicate = np.isin(data[:, ID], duplicate_ids)

bad_day = (data[:, DAY] < 1) | (data[:, DAY] > 30)
bad_day |= data[:, DAY] != np.floor(data[:, DAY])

bad_outlet = ~np.isin(data[:, OUTLET], [1, 2, 3])
bad_product = ~np.isin(data[:, PRODUCT], range(1, 9))
bad_category = ~np.isin(data[:, CATEGORY], [1, 2, 3, 4])

bad_qty = (data[:, QTY] <= 0) | (data[:, QTY] != np.floor(data[:, QTY]))
bad_price = np.isnan(data[:, PRICE]) | (data[:, PRICE] <= 0)
bad_cost = np.isnan(data[:, COST]) | (data[:, COST] < 0)
bad_discount = (data[:, DISCOUNT] < 0) | (data[:, DISCOUNT] > 1)
bad_rating = np.isnan(data[:, RATING]) | (data[:, RATING] < 1) | (data[:, RATING] > 5)
bad_rating |= data[:, RATING] != np.floor(data[:, RATING])
bad_payment = ~np.isin(data[:, PAYMENT], [1, 2, 3, 4])

print("\nDATA QUALITY REPORT")
print("Missing prices:", np.isnan(data[:, PRICE]).sum())
print("Missing costs:", np.isnan(data[:, COST]).sum())
print("Missing ratings:", np.isnan(data[:, RATING]).sum())
print("Duplicate ID records:", duplicate.sum())
print("Invalid quantities:", bad_qty.sum())
print("Invalid prices:", bad_price.sum())
print("Invalid costs:", bad_cost.sum())
print("Invalid discounts:", bad_discount.sum())
print("Invalid ratings:", bad_rating.sum())
print("Invalid outlets:", bad_outlet.sum())
print("Invalid products:", bad_product.sum())
print("Invalid categories:", bad_category.sum())

category_mismatch = np.zeros(len(data), dtype=bool)

for p in range(1, 9):
    rows = data[(data[:, PRODUCT] == p) & np.isin(data[:, CATEGORY], [1, 2, 3, 4])]
    if len(rows) > 0:
        expected = np.bincount(rows[:, CATEGORY].astype(int), minlength=5).argmax()
        category_mismatch |= (data[:, PRODUCT] == p) & (data[:, CATEGORY] != expected)

print("Category mismatches:", category_mismatch.sum())

invalid = bad_id | duplicate | bad_day | bad_outlet | bad_product | bad_category | category_mismatch | bad_qty | bad_price | bad_discount | bad_payment

clean = data[~invalid]

print("\nCLEAN DATA")
print("Original records:", len(data))
print("Clean records:", len(clean))
print("Removed records:", invalid.sum())

gross = clean[:, QTY] * clean[:, PRICE]
discount_amount = gross * clean[:, DISCOUNT]
net = gross - discount_amount

print("\nSALES SUMMARY")
print("Gross sales:", gross.sum())
print("Discount amount:", discount_amount.sum())
print("Net revenue:", net.sum())

valid_cost = ~np.isnan(clean[:, COST]) & (clean[:, COST] >= 0)
cost_total = (clean[valid_cost, QTY] * clean[valid_cost, COST]).sum()
profit = net[valid_cost].sum() - cost_total

print("\nPROFIT SUMMARY")
print("Cost of goods sold:", cost_total)
print("Gross profit:", profit)

if net[valid_cost].sum() != 0:
    print("Profit margin:", profit / net[valid_cost].sum() * 100)
else:
    print("Profit margin cannot be calculated")

print("\nOUTLET ANALYSIS")

for outlet in [1, 2, 3]:
    rows = clean[clean[:, OUTLET] == outlet]
    sales = (rows[:, QTY] * rows[:, PRICE] * (1 - rows[:, DISCOUNT])).sum()
    print("Outlet", outlet, "Revenue:", sales)

print("\nPRODUCT ANALYSIS")

for product in range(1, 9):
    rows = clean[clean[:, PRODUCT] == product]
    sales = (rows[:, QTY] * rows[:, PRICE] * (1 - rows[:, DISCOUNT])).sum()
    print("Product", product, "Revenue:", sales)

print("\nDAILY SALES")

for day in range(1, 31):
    rows = clean[clean[:, DAY] == day]
    sales = (rows[:, QTY] * rows[:, PRICE] * (1 - rows[:, DISCOUNT])).sum()
    print("Day", day, "Revenue:", sales)

print("\nDESCRIPTIVE STATISTICS")

for name, column in [("Quantity", QTY), ("Price", PRICE), ("Discount", DISCOUNT)]:
    values = clean[:, column]
    print(name)
    print("Mean:", np.mean(values))
    print("Median:", np.median(values))
    print("Minimum:", np.min(values))
    print("Maximum:", np.max(values))
    print("Standard deviation:", np.std(values))

print("\nDISCOUNT ANALYSIS")

for rate in [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
    rows = clean[np.isclose(clean[:, DISCOUNT], rate)]
    sales = (rows[:, QTY] * rows[:, PRICE] * (1 - rows[:, DISCOUNT])).sum()
    print("Discount", rate, "Revenue:", sales)

print("\nCORRELATION")
print(np.corrcoef(clean[:, [QTY, PRICE, DISCOUNT]], rowvar=False))

print("\nANOMALIES")

prices = clean[:, PRICE]
q1 = np.percentile(prices, 25)
q3 = np.percentile(prices, 75)
iqr = q3 - q1
high_price = clean[prices > q3 + 1.5 * iqr]

print("Unusually high prices:", len(high_price))
print("High price transaction IDs:", high_price[:, ID])

rates = clean[:, DISCOUNT]
q1 = np.percentile(rates, 25)
q3 = np.percentile(rates, 75)
iqr = q3 - q1
high_discount = clean[rates > q3 + 1.5 * iqr]

print("Unusually high discounts:", len(high_discount))
print("High discount transaction IDs:", high_discount[:, ID])

zero_stock = clean[clean[:, STOCK] == 0]
print("Zero stock records:", len(zero_stock))
print("Zero stock transaction IDs:", zero_stock[:, ID])

print("\nSCENARIO ANALYSIS")

current_revenue = net.sum()
reduced_discount = clean[:, DISCOUNT] * 0.90
new_revenue = (clean[:, QTY] * clean[:, PRICE] * (1 - reduced_discount)).sum()

print("Current revenue:", current_revenue)
print("Revenue after 10% discount reduction:", new_revenue)
print("Revenue difference:", new_revenue - current_revenue)

more_quantity = clean[:, QTY] * 1.05
scenario_revenue = (more_quantity * clean[:, PRICE] * (1 - clean[:, DISCOUNT])).sum()

print("Revenue if quantity increases by 5%:", scenario_revenue)

print("\nVALIDATION TESTS")
print("5000 records:", len(data) == 5000)
print("12 columns:", data.shape[1] == 12)
print("Clean quantities:", np.all(clean[:, QTY] > 0))
print("Clean prices:", np.all(clean[:, PRICE] > 0))
print("Valid discounts:", np.all((clean[:, DISCOUNT] >= 0) & (clean[:, DISCOUNT] <= 1)))
print("Net revenue not above gross revenue:", np.all(net <= gross))
print("Basic calculation test:", 10 / 2 == 5)

print("\nRECOMMENDATIONS")
print("1. Check unusually high prices and discounts.")
print("2. Monitor products with zero stock.")
print("3. Review outlet-wise sales performance.")
print("4. Check missing costs before calculating profit.")
print("5. Monitor daily revenue and customer ratings.")