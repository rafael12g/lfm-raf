# Diagnostic réseau et systèmes
Sources de référence à consulter : https://learn.microsoft.com/powershell/module/dnsclient/resolve-dnsname ; https://learn.microsoft.com/powershell/module/nettcpip/test-netconnection ; https://man7.org/linux/man-pages/man8/ip.8.html
Windows : ipconfig /all affiche la configuration ; Resolve-DnsName -Name example.com -Server 192.168.1.10 teste un serveur DNS ; Test-NetConnection -ComputerName 192.168.1.10 -Port 53 teste TCP uniquement. ICMP ne prouve pas le fonctionnement de DNS. Un DNS récursif n'a pas besoin de zone locale google.com.
Linux : ip -br a ; ip route ; ss -lntup ; systemctl status NOM.service ; journalctl -u NOM.service -n 50 ; getent hosts example.com. Vérifier le nom réel du service avant modification.
Docker : docker ps -a ; docker logs --tail 50 CONTENEUR ; docker inspect CONTENEUR. Ne pas supprimer de volume pour diagnostiquer.
Proxmox : pveversion -v ; qm list ; pct list ; pvesm status. Vérifier stockage et sauvegardes avant modification.
