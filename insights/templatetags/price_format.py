"""Display monetary amounts with Vietnamese thousands separators."""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from django import template

register = template.Library()

@register.filter
def price_vn(value):
    try:
        amount = Decimal(str(value)).quantize(Decimal('1'), rounding=ROUND_HALF_UP)
        return f'{amount:,.0f}'.replace(',', '.')
    except (InvalidOperation, TypeError, ValueError):
        return ''
