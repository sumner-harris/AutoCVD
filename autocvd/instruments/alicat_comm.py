# -*- coding: utf-8 -*-
"""
Created on Thu Mar 18 12:44:52 2021

"""

import socket

DEFAULT_TIMEOUT_S = 1.0


def command(msg, ADDRESS, PORT, timeout_s=DEFAULT_TIMEOUT_S):
    endpoint = (str(ADDRESS), int(PORT))
    timeout_s = float(timeout_s)

    try:
        with socket.create_connection(endpoint, timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            sock.sendall(bytes(str(msg) + ' \r', 'utf-8'))
            ans = sock.recv(1024)
    except socket.timeout as exc:
        raise TimeoutError(
            f"Timed out communicating with Alicat at {endpoint[0]}:{endpoint[1]}"
        ) from exc

    if not ans:
        raise ConnectionError(
            f"Alicat at {endpoint[0]}:{endpoint[1]} closed the connection without a response"
        )

    return ans.decode('utf-8')

def read_flow_data(response):
    try:
        data = response.split(' ')
        
        values = {
                'Unit ID':data[0],
                'Absolute Pressure':float(data[1]),
                'Temperature':float(data[2]),
                'Volumetric Flow':float(data[3]),
                'Standard (Mass) Flow':float(data[4]),
                'Setpoint':float(data[5]),
                'Gas':data[-1].replace('\r','')
                }
        
        return values
    except Exception as e:
        print(e)
        print(response, data)

def gas_number(gas):
    gas_values = {
                'N2':'ag8',
                'Ar':'ag1',
                'He':'ag7',
                'O2':'ag11',
                'Air':'ag0',
                'H2':'ag6',
                'Kr':'ag17',
                'Xe':'ag18'
            }
    return gas_values[gas]
