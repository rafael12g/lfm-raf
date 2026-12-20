"""Domain experts; one expert active per prompt. Groups do not use test labels."""
GROUPS={
 "network":["tcp","tcpdiag","vlan","ipv4","dhcp","route","nat"],
 "systems":["linux","disk","permissions","ssh","docker","dockerdata","proxmox"],
 "enterprise":["dns","ad","gpo","ntfs","monitor","backup"],
 "developer":["python","http","git","llm","other"],
}
LABEL_GROUP={label:group for group,labels in GROUPS.items() for label in labels}
