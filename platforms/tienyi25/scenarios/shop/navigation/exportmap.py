import requests
import json
import argparse


def get_all_poi(host, port):

    url = (
        f"http://{host}:{port}"
        "/api/core/navigation/v1/poi"
    )

    print("[GET]", url)

    r = requests.get(
        url,
        timeout=5
    )

    r.raise_for_status()

    return r.json()["pois"]



def main():

    parser=argparse.ArgumentParser()

    parser.add_argument(
        "--host",
        default="127.0.0.1"
    )

    parser.add_argument(
        "--port",
        default=9090,
        type=int
    )


    parser.add_argument(
        "--output",
        default="all_poi.json"
    )

    args=parser.parse_args()


    pois=get_all_poi(
        args.host,
        args.port
    )


    result=[]

    for i,p in enumerate(pois):

        result.append(
            {
                "id":i+1,
                "name":p["name"],
                "x":p["x"],
                "y":p["y"],
                "yaw":p["yaw"]
            }
        )


    with open(
        args.output,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=4,
            ensure_ascii=False
        )


    print(
        f"导出完成，共{len(result)}个点"
    )


if __name__=="__main__":
    main()