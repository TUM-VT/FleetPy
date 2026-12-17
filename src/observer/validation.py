"""Check IDs and nested values shared by the observer modules.

Each domain validates its own relationships, such as a vehicle's plan ID.
This module checks which objects can cross the boundary before copying them.
"""

from dataclasses import fields, is_dataclass


_RECORD_TYPES = set()
_SCALAR_TYPES = (type(None), bool, int, float, str)


def register_record(cls):
    """Register the exact class produced by the dataclass decorator.

    Record modules import this function as they define their classes. Keeping
    the dependency in that direction lets a validator define its own records
    without requiring this module to import the validator in return.
    """
    if not isinstance(cls, type) or not is_dataclass(cls):
        raise TypeError("Observer records must be dataclasses")
    _RECORD_TYPES.add(cls)
    return cls


def is_request_id(value):
    """Accept integer, string and nested tuple IDs while excluding booleans."""
    if type(value) in (int, str):
        return True
    return type(value) is tuple and all(is_request_id(item) for item in value)


def validate_data(value):
    """Reject foreign objects and cycles in an observer value tree.

    Accepted records, containers and scalars retain their original ID types.
    Dictionary keys must be supported request-ID-shaped values. This check does
    not validate the operational completeness of a fleet snapshot.
    """
    # Track ancestors on the current path. Two branches may share the same
    # record, but a reference back to an ancestor would create a cycle.
    active = set()

    def visit(item, path):
        item_type = type(item)
        if item_type in _SCALAR_TYPES:
            return
        if item_type not in _RECORD_TYPES and item_type not in (list, tuple, dict):
            raise TypeError(f"Unsupported data at {path}: {item_type.__name__}")
        identity = id(item)
        if identity in active:
            raise ValueError(f"Cyclic data at {path}")
        active.add(identity)
        try:
            if item_type in _RECORD_TYPES:
                record_fields = fields(item)
                field_names = {record_field.name for record_field in record_fields}
                # A dynamically attached attribute could carry a live object
                # past a traversal of the declared dataclass fields.
                if set(vars(item)) != field_names:
                    raise TypeError(f"Unexpected or missing data fields at {path}")
                for record_field in record_fields:
                    visit(getattr(item, record_field.name), f"{path}.{record_field.name}")
            elif item_type is dict:
                for key, entry in item.items():
                    if not is_request_id(key):
                        raise TypeError(f"Unsupported data key at {path}: {type(key).__name__}")
                    visit(entry, f"{path}[{key!r}]")
            else:
                for index, entry in enumerate(item):
                    visit(entry, f"{path}[{index}]")
        finally:
            active.remove(identity)

    visit(value, "data")


def validate_operator_id(op_id):
    """Validate an operator identifier without accepting a boolean."""
    if type(op_id) is not int:
        raise TypeError("Operator ID must be an integer")


def validate_request_ids(rid_structs):
    """Preserve query order and reject a bare string before it splits into characters."""
    if isinstance(rid_structs, (str, bytes, bytearray)):
        raise TypeError("Request identifiers must be supplied as a sequence of IDs")
    rid_structs = list(rid_structs)
    if any(not is_request_id(rid) for rid in rid_structs):
        raise TypeError("Unsupported planning request identifier")
    return rid_structs
