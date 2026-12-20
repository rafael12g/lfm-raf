"""Reference VLSM allocator, Python standard library only."""
import ipaddress

def allocate_vlsm(cidr, needs):
    parent = ipaddress.IPv4Network(cidr, strict=False)
    if not needs or any(type(h) is not int or h < 1 for h in needs):
        raise ValueError("Nombre d'hôtes entier positif requis")
    cursor = int(parent.network_address)
    rows = []
    for h in sorted(needs, reverse=True):
        size = 1 << (h + 1).bit_length()
        if size > parent.num_addresses:
            raise ValueError("Espace insuffisant")
        cursor = ((cursor + size - 1) // size) * size
        if cursor + size - 1 > int(parent.broadcast_address):
            raise ValueError("Espace insuffisant")
        subnet = ipaddress.IPv4Network((cursor, 32 - (size.bit_length() - 1)))
        if not subnet.subnet_of(parent) or any(subnet.overlaps(r["network"]) for r in rows):
            raise ValueError("Chevauchement ou sortie du réseau")
        rows.append({
            "hosts": h,
            "network": subnet,
            "mask": str(subnet.netmask),
            "first": str(subnet.network_address + 1),
            "last": str(subnet.broadcast_address - 1),
            "broadcast": str(subnet.broadcast_address),
        })
        cursor += size
    return rows

if __name__ == "__main__":
    for row in allocate_vlsm("192.168.10.0/24", [100, 50, 25, 10]):
        print(row)
